"""Step / reset wrapper around the precalciner physics simulator.

This is the gym-style surface the student interacts with. Deliberately
*not* typed as a Gymnasium ``Env`` (avoids a heavyweight dependency); we
mirror the same shape with plain dicts so trajectories are easy to
serialise and inspect.

Design notes:

* ``Action`` and ``Observation`` are plain dicts of floats. No numpy
  arrays in the public surface — easier to serialise to JSON / parquet,
  easier to plot, easier to reason about.
* ``step`` does *not* return a reward. Per the project brief the student
  is doing imitation / preference learning; the reward function is
  something they design, not something we encode. The raw signals they
  would use to construct one are returned in ``info`` (heat-flow
  breakdown, task metrics from :func:`task.score_step`, envelope-clamp
  record).
* The simulator's batch ``simulate(n_steps, …)`` is reused under the
  hood by stepping it one step at a time and carrying state across
  calls. This avoids duplicating the physics and means parameter
  changes flow through automatically.
* The fuel cap (``FuelHeatingParams.pc_fuel_max``) is *lifted* in the
  default config so that ``pc_fuel_power`` is a meaningful action across
  its full envelope. The cap was originally fit for shutdown handling
  and silently neutralised fuel as a control above ~95 GJ/h actual
  input — verified against the stability contract that lifting it does
  not destabilise the simulator.
"""

from __future__ import annotations

import warnings
from typing import TypedDict

import numpy as np

from cement_pc_sim._internal.heat_transfer_model import (
    CalcinationKineticsParams,
    FuelHeatingParams,
    GasFlowExchangeParams,
    HeatFlowContribution,
    HeatTransferSimulator,
    MaterialHeatSinkParams,
    SimulationConfig,
    SimulationInputs,
    SimulationState,
    StageCalcination,
    StageTemperatures,
)
from cement_pc_sim.envelope import (
    Envelope,
    clamp_action,
)
from cement_pc_sim._internal.steady_state import (
    default_table,
    lookup_steady_state,
)
from cement_pc_sim.task import (
    NOMINAL_OPERATING_POINT,
    ControlTask,
    score_step,
)


class Action(TypedDict, total=False):
    material_flow: float       # t/h
    pc_fuel_power: float       # GJ/h
    fan_speed: float           # %
    # Boundary-condition fields (have sensible defaults, student rarely sets):
    kiln_fuel_power: float
    kiln_temp: float
    tertiary_air_temp: float
    kiln_exhaust_gas_temp: float


class Observation(TypedDict):
    t_pc: float
    t_cy4: float
    t_cy3: float
    doc_pc: float
    doc_cy4: float
    doc_cy3: float
    doc_exit_pct: float
    co2_pc: float
    co2_cy4: float
    co2_cy3: float
    sim_time_min: float


# Default boundary conditions — the student can override via the action
# dict, but most experiments treat these as fixed.
_DEFAULT_BOUNDARY: dict[str, float] = {
    "kiln_fuel_power": 180.0,
    "kiln_temp": 950.0,
    "tertiary_air_temp": 700.0,
    "kiln_exhaust_gas_temp": 900.0,
}

def default_config() -> SimulationConfig:
    """The shipped default config: fuel cap lifted + steady-state-refitted params.

    Parameters refit against MOK plant steady-state windows
    (``refit_steady_state.py``) — see that script's docstring for method.
    Refit reduced steady-state loss 13× and pulled the simulator's fixed
    points toward realistic operating points (T_pc≈873 °C, DoC≈0.87 at
    plant-typical controls of m=130 t/h, q=130 GJ/h, fan=83 %).

    The fuel cap is lifted because the cap was fit to handle shutdown
    transients and silently neutralised fuel as a control above ~95 GJ/h
    actual input.

    Stability contract is re-validated against this config in
    ``test_stability.py``.
    """
    return SimulationConfig(
        dt_mins=5.0,
        fuel_heating=FuelHeatingParams(
            pc_fuel_slope=12.584,
            kiln_fuel_slope=9.315,
            pc_fuel_max=1e6,
            kiln_fuel_max=1e6,
            thermal_mass_effective=8.244,
        ),
        gas_flow_exchange=GasFlowExchangeParams(
            k_pc_to_cy4=0.751,
            k_cy4_to_cy3=0.248,
        ),
        material_heat_sink=MaterialHeatSinkParams(
            material_cooling_scale=0.050,
        ),
        calcination_kinetics=CalcinationKineticsParams(
            effective_pre_exponential=1.224e7,
        ),
    )


class ProcessEnv:
    """Step / reset wrapper around HeatTransferSimulator."""

    def __init__(self,
                 config: SimulationConfig | None = None,
                 envelope: Envelope | None = None,
                 task: ControlTask | None = None) -> None:
        self.config = config if config is not None else default_config()
        self.envelope = envelope if envelope is not None else Envelope()
        self.task = task if task is not None else ControlTask()
        self._sim = HeatTransferSimulator(self.config)
        self._state: dict[str, float] | None = None
        self._sim_time_min: float = 0.0
        self._clamp_warned: bool = False

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def reset(self,
              controls: Action | None = None,
              seed: int | None = None) -> Observation:  # noqa: ARG002 (seed reserved for future stochastic init)
        """Initialise at the steady state for ``controls``.

        Uses the precomputed steady-state table for a warm start, then
        runs a short refinement to snap to the local fixed point. Fast
        (~5–10 ms per reset) — appropriate for RL-style usage where
        reset is called frequently.

        ``controls`` outside the table grid get extrapolated as the
        boundary value of the nearest grid cell. Outside the operating
        envelope they're also clamped (same logic as ``step``).
        """
        if controls is None:
            controls = dict(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]

        clamped, _ = clamp_action(dict(controls), self.envelope)
        state = lookup_steady_state(default_table(),
                                    {"material_flow": clamped["material_flow"],
                                     "pc_fuel_power": clamped["pc_fuel_power"],
                                     "fan_speed": clamped["fan_speed"]},
                                    config=self.config,
                                    refine=True)
        self._state = dict(state)
        self._sim_time_min = 0.0
        return self._observation()

    def step(self, action: Action) -> tuple[Observation, dict]:
        """Advance the sim by one ``dt_mins``. Returns ``(observation, info)``.

        ``info`` includes:
          - ``"clamped"``: ``{control_name: bool}`` — which controls were
            clipped to the envelope.
          - ``"task"``: a :class:`task.TaskMetrics` from
            :func:`task.score_step`.
          - ``"heat_flows"``: per-module ``q_total`` for the step.
        """
        if self._state is None:
            raise RuntimeError("ProcessEnv.step called before reset()")

        clamped, clamp_record = clamp_action(dict(action), self.envelope)  # type: ignore[arg-type]
        if any(clamp_record.values()) and not self._clamp_warned:
            warnings.warn(
                "ProcessEnv: action clamped to envelope. Subsequent clamps "
                "will not be warned about; check info['clamped'] per step.",
                stacklevel=2,
            )
            self._clamp_warned = True

        full = {**_DEFAULT_BOUNDARY, **clamped}
        heat_flows = self._step_in_place(full)

        obs = self._observation()
        metrics = score_step(
            self.task,
            t_pc=obs["t_pc"],
            doc_exit_pct=obs["doc_exit_pct"],
            pc_fuel_power=full["pc_fuel_power"],
            material_flow=full["material_flow"],
        )
        info = {
            "clamped": clamp_record,
            "task": metrics,
            "heat_flows": heat_flows,
        }
        return obs, info

    def _step_in_place(self, full: dict[str, float]) -> dict[str, float]:
        """Run one simulator timestep using the carried state, mutating self._state.

        We reimplement the per-step body of ``HeatTransferSimulator.simulate``
        rather than calling it with ``n_steps=2`` because the batch API
        re-initialises DoC from ``config.initial_doc_*`` at index 0, which
        would silently wipe our carried DoC every step. Calling each
        module's ``compute()`` directly keeps DoC carry-over correct.
        """
        s = self._state
        assert s is not None
        dt_h = self.config.dt_mins / 60.0

        state = SimulationState(
            temps=StageTemperatures(t_pc=s["t_pc"], t_cy4=s["t_cy4"], t_cy3=s["t_cy3"]),
            t_mins=self._sim_time_min,
            t_since_fuel_restart=None,
            in_warmup_phase=False,
            calcination=StageCalcination(
                doc_pc=s["doc_pc"], doc_cy4=s["doc_cy4"], doc_cy3=s["doc_cy3"],
                co2_pc=s["co2_pc"], co2_cy4=s["co2_cy4"], co2_cy3=s["co2_cy3"],
            ),
        )
        inputs = SimulationInputs(
            pc_fuel_power=full["pc_fuel_power"],
            kiln_fuel_power=full["kiln_fuel_power"],
            kiln_temp=full["kiln_temp"],
            fan_speed=full["fan_speed"],
            material_flow=full["material_flow"],
            dt_h=dt_h,
            tertiary_air_temp=full["tertiary_air_temp"],
            kiln_exhaust_gas_temp=full["kiln_exhaust_gas_temp"],
        )

        total_dT = HeatFlowContribution()
        heat_flows: dict[str, float] = {}
        for module in self._sim.modules:
            contribution = module.compute(state, inputs)
            total_dT = total_dT + contribution
            heat_flows[f"q_{module.name}"] = float(contribution.q_total)

        # Read DoC update from the kinetics module (it sets
        # ``next_calcination`` as a side-effect of compute()).
        next_calc = self._sim.calcination_module.next_calcination
        if next_calc is not None:
            s["doc_pc"] = float(next_calc.doc_pc)
            s["doc_cy4"] = float(next_calc.doc_cy4)
            s["doc_cy3"] = float(next_calc.doc_cy3)
            s["co2_pc"] = float(next_calc.co2_pc)
            s["co2_cy4"] = float(next_calc.co2_cy4)
            s["co2_cy3"] = float(next_calc.co2_cy3)

        # Euler integrate temperatures and clamp to physical bounds, mirroring
        # HeatTransferSimulator.simulate's clamping logic.
        s["t_pc"] = float(np.clip(s["t_pc"] + dt_h * total_dT.dT_pc,
                                  self.config.t_ambient, 1200.0))
        s["t_cy4"] = float(np.clip(s["t_cy4"] + dt_h * total_dT.dT_cy4,
                                   self.config.t_ambient, 1200.0))
        s["t_cy3"] = float(np.clip(s["t_cy3"] + dt_h * total_dT.dT_cy3,
                                   self.config.t_ambient, 1200.0))

        self._sim_time_min += self.config.dt_mins
        return heat_flows

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _observation(self) -> Observation:
        s = self._state
        assert s is not None
        return {
            "t_pc": s["t_pc"],
            "t_cy4": s["t_cy4"],
            "t_cy3": s["t_cy3"],
            "doc_pc": s["doc_pc"],
            "doc_cy4": s["doc_cy4"],
            "doc_cy3": s["doc_cy3"],
            "doc_exit_pct": s["doc_pc"] * 100.0,
            "co2_pc": s["co2_pc"],
            "co2_cy4": s["co2_cy4"],
            "co2_cy3": s["co2_cy3"],
            "sim_time_min": self._sim_time_min,
        }
