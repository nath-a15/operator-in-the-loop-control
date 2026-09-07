"""Precomputed steady-state lookup for ProcessEnv.reset().

Why a precomputed table
-----------------------
``ProcessEnv.reset(controls=...)`` needs to land the student at the steady
state for *their* chosen controls — otherwise the first hour of every
trajectory is dominated by transients of an arbitrary initial condition,
not the controller's actual choices.

Computing the steady state on every reset by running the sim forward for
12 sim-hours is correct but slow (~30 ms per reset on the dev machine).
For RL-style usage where reset happens hundreds of times per training
loop that's a real bottleneck.

So we precompute steady states on a small regular grid of
``(material_flow, pc_fuel_power, fan_speed)``, ship the table as JSON
(under 10 KB), and at reset time:

1. Trilinear-interpolate from the grid to get a warm start.
2. Run the sim forward briefly (default: 30 sim-min) to refine.

The refinement step is what makes the interpolation safe — even if the
state-vs-controls surface is non-linear, the brief forward run pulls us
to the actual fixed point.

The whole module has no scipy dependency on purpose: trilinear interp on
a regular grid is 20 lines of numpy. The student's environment stays
slim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cement_pc_sim._internal.heat_transfer_model import (
    HeatTransferSimulator,
    SimulationConfig,
)


# Default grid for the share package. Centred around the MOK plant
# operating range (m≈130, q≈130, fan≈83) and spanning the envelope.
DEFAULT_GRID: dict[str, list[float]] = {
    "material_flow": [90.0, 110.0, 130.0, 150.0, 180.0],
    "pc_fuel_power": [60.0, 90.0, 130.0, 160.0, 200.0],
    "fan_speed":     [50.0, 70.0, 83.0, 100.0],
}

# State keys stored at each grid point.
STATE_KEYS: tuple[str, ...] = (
    "t_pc", "t_cy4", "t_cy3",
    "doc_pc", "doc_cy4", "doc_cy3",
    "co2_pc", "co2_cy4", "co2_cy3",
)

# How long to hold controls fixed when computing a single grid point's
# steady state. 24 sim-hours is comfortably past the ~12 h transient
# tail observed empirically.
_TABLE_BUILD_SIM_HOURS = 24.0
# Refinement run length when interpolating at reset. Short enough to be
# fast, long enough that the interp warm start corrects to the local
# fixed point.
_REFINE_SIM_MINUTES = 30.0

# Default boundary conditions used both during table build and at reset.
# These match ProcessEnv's _DEFAULT_BOUNDARY — the steady state is only
# meaningful for a fixed boundary set.
_DEFAULT_BOUNDARY: dict[str, float] = {
    "kiln_fuel_power": 180.0,
    "kiln_temp": 950.0,
    "tertiary_air_temp": 700.0,
    "kiln_exhaust_gas_temp": 900.0,
}


# =============================================================================
# Building the table
# =============================================================================


def _hold_fixed(config: SimulationConfig, controls: dict[str, float],
                sim_hours: float) -> dict[str, float]:
    """Hold controls constant for ``sim_hours`` and return the final state.

    Used both for table generation (24 h) and reset refinement (30 min).
    """
    full = {**_DEFAULT_BOUNDARY, **controls}
    n_steps = max(2, int(sim_hours * 60.0 / config.dt_mins))
    sim = HeatTransferSimulator(config)
    ones = np.ones(n_steps)
    result = sim.simulate(
        initial_temps={"t_pc": 875.0, "t_cy4": 825.0, "t_cy3": 750.0},
        pc_fuel_power=ones * full["pc_fuel_power"],
        kiln_fuel_power=ones * full["kiln_fuel_power"],
        kiln_temps=ones * full["kiln_temp"],
        fan_speeds=ones * full["fan_speed"],
        material_flows=ones * full["material_flow"],
        n_steps=n_steps,
        tertiary_air_temps=ones * full["tertiary_air_temp"],
        kiln_exhaust_gas_temps=ones * full["kiln_exhaust_gas_temp"],
    )
    return {k: float(result[k][-1]) for k in STATE_KEYS}


def build_table(config: SimulationConfig | None = None,
                grid: dict[str, list[float]] | None = None) -> dict[str, Any]:
    """Precompute steady states across the grid.

    Returns a dict with:
      - ``"grid"``: the grid axes (control-name → list of values)
      - ``"states"``: nested list ``[i_m][i_q][i_f]`` of state dicts
    """
    config = config if config is not None else SimulationConfig()
    grid = grid if grid is not None else DEFAULT_GRID

    m_axis = grid["material_flow"]
    q_axis = grid["pc_fuel_power"]
    f_axis = grid["fan_speed"]

    states: list[list[list[dict[str, float]]]] = []
    for m in m_axis:
        plane: list[list[dict[str, float]]] = []
        for q in q_axis:
            row: list[dict[str, float]] = []
            for f in f_axis:
                row.append(_hold_fixed(config, {
                    "material_flow": m,
                    "pc_fuel_power": q,
                    "fan_speed": f,
                }, sim_hours=_TABLE_BUILD_SIM_HOURS))
            plane.append(row)
        states.append(plane)

    return {"grid": grid, "states": states}


def save_table(table: dict[str, Any], path: Path | str) -> None:
    Path(path).write_text(json.dumps(table, indent=2))


def load_table(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


# =============================================================================
# Lookup
# =============================================================================


def _bracket(axis: list[float], v: float) -> tuple[int, int, float]:
    """Return ``(i_lo, i_hi, t)`` so that ``v ≈ axis[i_lo] + t*(axis[i_hi]-axis[i_lo])``.

    Clamps to the axis range — values outside the grid get extrapolated as
    the boundary value (i.e. ``t==0`` or ``t==1`` at the nearer edge).
    """
    n = len(axis)
    if v <= axis[0]:
        return 0, min(1, n - 1), 0.0
    if v >= axis[-1]:
        return max(0, n - 2), n - 1, 1.0
    for i in range(n - 1):
        if axis[i] <= v <= axis[i + 1]:
            t = (v - axis[i]) / (axis[i + 1] - axis[i])
            return i, i + 1, t
    # Should not reach here, but be defensive.
    return n - 2, n - 1, 1.0


def trilinear_interp(table: dict[str, Any], controls: dict[str, float]) -> dict[str, float]:
    """Trilinear interpolation of state from the precomputed grid."""
    grid = table["grid"]
    states = table["states"]
    im_lo, im_hi, tm = _bracket(grid["material_flow"], controls["material_flow"])
    iq_lo, iq_hi, tq = _bracket(grid["pc_fuel_power"], controls["pc_fuel_power"])
    if_lo, if_hi, tf = _bracket(grid["fan_speed"], controls["fan_speed"])

    weights = [
        ((im_lo, iq_lo, if_lo), (1 - tm) * (1 - tq) * (1 - tf)),
        ((im_lo, iq_lo, if_hi), (1 - tm) * (1 - tq) * tf),
        ((im_lo, iq_hi, if_lo), (1 - tm) * tq * (1 - tf)),
        ((im_lo, iq_hi, if_hi), (1 - tm) * tq * tf),
        ((im_hi, iq_lo, if_lo), tm * (1 - tq) * (1 - tf)),
        ((im_hi, iq_lo, if_hi), tm * (1 - tq) * tf),
        ((im_hi, iq_hi, if_lo), tm * tq * (1 - tf)),
        ((im_hi, iq_hi, if_hi), tm * tq * tf),
    ]

    out: dict[str, float] = {k: 0.0 for k in STATE_KEYS}
    for (im, iq, ifn), w in weights:
        if w == 0.0:
            continue
        s = states[im][iq][ifn]
        for k in STATE_KEYS:
            out[k] += w * s[k]
    return out


def lookup_steady_state(table: dict[str, Any], controls: dict[str, float],
                        config: SimulationConfig | None = None,
                        refine: bool = True) -> dict[str, float]:
    """Return the steady-state ``state`` dict for ``controls``.

    Two-step strategy:
      1. Trilinear-interpolate from the precomputed grid for a warm start.
      2. (If ``refine``) Hold controls fixed for ``_REFINE_SIM_MINUTES`` so
         the warm start converges to the actual local fixed point.

    Setting ``refine=False`` returns the pure interpolation — useful for
    tests and for cases where the controls land exactly on a grid point.
    """
    interp = trilinear_interp(table, controls)
    if not refine:
        return interp

    config = config if config is not None else SimulationConfig()
    full = {**_DEFAULT_BOUNDARY, **controls}
    n_steps = max(2, int(_REFINE_SIM_MINUTES / config.dt_mins))
    sim = HeatTransferSimulator(config)
    ones = np.ones(n_steps)

    # Refine: start the sim from interp's temperatures. DoC initial state
    # is set via config (the simulator's batch API doesn't accept DoC as
    # an init arg), so we patch the config briefly.
    refined_config = config.model_copy(update={
        "initial_doc_pc": interp["doc_pc"],
        "initial_doc_cy4": interp["doc_cy4"],
        "initial_doc_cy3": interp["doc_cy3"],
    })
    sim = HeatTransferSimulator(refined_config)

    result = sim.simulate(
        initial_temps={"t_pc": interp["t_pc"], "t_cy4": interp["t_cy4"],
                       "t_cy3": interp["t_cy3"]},
        pc_fuel_power=ones * full["pc_fuel_power"],
        kiln_fuel_power=ones * full["kiln_fuel_power"],
        kiln_temps=ones * full["kiln_temp"],
        fan_speeds=ones * full["fan_speed"],
        material_flows=ones * full["material_flow"],
        n_steps=n_steps,
        tertiary_air_temps=ones * full["tertiary_air_temp"],
        kiln_exhaust_gas_temps=ones * full["kiln_exhaust_gas_temp"],
    )
    return {k: float(result[k][-1]) for k in STATE_KEYS}


# =============================================================================
# Built-in table loader (lazy)
# =============================================================================


_TABLE_PATH = Path(__file__).parent / "steady_states.json"
_cached_table: dict[str, Any] | None = None


def default_table() -> dict[str, Any]:
    """Return the table shipped with the package, loading on first access."""
    global _cached_table
    if _cached_table is None:
        if not _TABLE_PATH.exists():
            raise FileNotFoundError(
                f"Steady-state table not found at {_TABLE_PATH}. "
                "Run `python -m cement_pc_sim."
                "steady_state` to regenerate it."
            )
        _cached_table = load_table(_TABLE_PATH)
    return _cached_table


def main() -> None:
    """Regenerate the shipped table. Run as a one-off after parameter changes."""
    from cement_pc_sim.process_env import default_config
    print(f"Building steady-state table at {_TABLE_PATH}...")
    config = default_config()
    table = build_table(config=config)
    save_table(table, _TABLE_PATH)
    n = len(DEFAULT_GRID["material_flow"]) * len(DEFAULT_GRID["pc_fuel_power"]) \
        * len(DEFAULT_GRID["fan_speed"])
    print(f"Wrote {n} grid points to {_TABLE_PATH}")


if __name__ == "__main__":
    main()
