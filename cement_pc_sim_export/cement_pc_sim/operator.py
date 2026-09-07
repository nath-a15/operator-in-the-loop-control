"""Reference operator policy — competent baseline, not ground truth.

Three-layer design, deliberately transparent so the student's imitation
learner has to *infer* structure from observed trajectories rather than
clone a black box:

1. **Multi-loop PI skeleton with safety handover.**
   - Outer: ``pc_fuel_power`` tracks ``doc_exit_pct`` against the task's
     target band via PID on DoC error.
   - Inner: ``fan_speed`` holds ``t_pc`` within the task's soft band via
     PID on temperature.
   - ``material_flow`` follows an exogenous schedule.
   - Safety handover: as ``t_pc`` enters the upper 10 °C of the soft
     band, the fuel loop's upper rail squeezes downward *before* the
     DoC loop demands more — anticipatory behaviour an imitation
     learner should pick up.

2. **Human-shaped overlays.** Decision latency, deadbands, rate limits,
   small additive noise. These are what make the trajectory
   *behaviourally interesting* — a pure PI controller is too clean and
   imitation learners overfit to it.

3. **Sparse skilled interventions.** When the schedule shows a feed
   ramp coming within ``feedforward_lookahead_min``, bump
   ``pc_fuel_power`` by a fixed feedforward term so DoC doesn't sag
   when the load increases. Rare, recognisable events that reward
   latent-intent modelling.

Read this file before reading the demonstration trajectories — it makes
the data make sense.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from cement_pc_sim.schedules import Schedule
from cement_pc_sim.task import (
    NOMINAL_OPERATING_POINT,
    ControlTask,
    Objective,
    TaskMetrics,
    score_step,
)


class OperatorConfig(BaseModel):
    """Tuneable bits of the reference operator. All values are deliberately
    set in physical units (no normalisation) so the student can read them
    against the task definition.
    """

    # PI gains — kept low so the operator does not over-react.
    fuel_kp: float = 1.5            # GJ/h per (% DoC error)
    fuel_ki: float = 0.05           # GJ/h per (% DoC · sim-min)
    fan_kp: float = 0.6             # % per °C (T error)
    fan_ki: float = 0.02            # % per (°C · sim-min)

    # Decision cadence: actions only update every ``decision_interval_min``
    # sim-minutes. Operators don't fidget — they read the screen once
    # every 10–20 minutes.
    decision_interval_min: float = 15.0

    # Deadbands — small errors don't trigger action.
    doc_deadband_pct: float = 0.5
    t_deadband_c: float = 3.0

    # Rate limits per *decision*, not per step.
    fuel_rate_limit_gj_h: float = 10.0
    fan_rate_limit_pct: float = 5.0

    # Additive Gaussian noise on committed actions (σ as a fraction of the
    # action's envelope range). Seeded for reproducibility.
    action_noise_sigma_frac: float = 0.02

    # Safety handover: when t_pc is within ``safety_band_c`` of the soft
    # band's upper limit, the fuel loop's upper rail is reduced linearly
    # toward zero.
    safety_band_c: float = 10.0

    # Sparse intervention: if a ramp begins within
    # ``feedforward_lookahead_min``, add ``feedforward_bump_gj_h`` to fuel.
    feedforward_lookahead_min: float = 5.0
    feedforward_bump_gj_h: float = 8.0

    # Default initial setpoints — start at the nominal so the operator
    # doesn't ramp from zero.
    initial_pc_fuel_power: float = NOMINAL_OPERATING_POINT["pc_fuel_power"]  # 110.0
    initial_fan_speed: float = NOMINAL_OPERATING_POINT["fan_speed"]           # 83.0

    # Hidden objective the operator implicitly weighs trajectories
    # against. The student does NOT see this in the shipped package —
    # only the operator's actions and the comparison outputs. Different
    # personas have different ``private_objective`` weights, so they
    # genuinely disagree on which trajectories are better. The student's
    # job is to *infer* these weights from observed comparisons — they
    # don't get to look at this field directly.
    private_objective: Objective = Field(default_factory=Objective)

    # accept_or_override: how close must a suggested action be to the
    # operator's own preferred action to be accepted? Outside these
    # tolerances the operator overrides.
    accept_fuel_tol_gj_h: float = 8.0
    accept_fan_tol_pct: float = 5.0

    # preference: cost margin below which two trajectories are
    # considered indifferent (return 0 instead of ±1).
    preference_indifference_margin: float = 0.5


@dataclass
class _LoopState:
    pc_fuel_power: float
    fan_speed: float
    fuel_integral: float = 0.0      # ∫ doc_error dt (% · sim-min)
    fan_integral: float = 0.0       # ∫ t_error dt (°C · sim-min)
    last_decision_min: float = -1e9  # very negative — first call decides


class ReferenceOperator:
    """Stateful operator: stores PI integrals + last-decision time.

    The operator is queried every step but only updates its committed
    action every ``decision_interval_min``. Between decisions it returns
    its previous action.
    """

    def __init__(self, task: ControlTask | None = None,
                 config: OperatorConfig | None = None,
                 envelope_for_noise=None,
                 seed: int = 0) -> None:
        self.task = task if task is not None else ControlTask()
        self.config = config if config is not None else OperatorConfig()
        self._envelope = envelope_for_noise
        self._seed = seed
        self._loop = _LoopState(
            pc_fuel_power=self.config.initial_pc_fuel_power,
            fan_speed=self.config.initial_fan_speed,
        )
        # Use a private numpy RandomState so reproducibility doesn't depend
        # on global state. Imported lazily to avoid the dep at module top.
        import numpy as np
        self._rng = np.random.RandomState(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = seed
        import numpy as np
        self._rng = np.random.RandomState(self._seed)
        self._loop = _LoopState(
            pc_fuel_power=self.config.initial_pc_fuel_power,
            fan_speed=self.config.initial_fan_speed,
        )

    def act(self, observation: dict, schedule: Schedule, sim_time_min: float) -> dict:
        """Return ``{material_flow, pc_fuel_power, fan_speed}`` for this step."""
        cfg = self.config
        loop = self._loop

        # Material flow is exogenous — directly from schedule.
        material_flow = schedule(sim_time_min)

        # Decide whether to update the committed action this step.
        should_decide = (sim_time_min - loop.last_decision_min) >= cfg.decision_interval_min

        if should_decide:
            self._update_pi(observation, schedule, sim_time_min)
            loop.last_decision_min = sim_time_min

        return {
            "material_flow": material_flow,
            "pc_fuel_power": loop.pc_fuel_power,
            "fan_speed": loop.fan_speed,
        }

    # ------------------------------------------------------------------
    # internals — PI + overlays + interventions
    # ------------------------------------------------------------------

    def _update_pi(self, obs: dict, schedule: Schedule, sim_time_min: float) -> None:
        cfg = self.config
        loop = self._loop
        task = self.task

        # ----- DoC → PC fuel (outer loop) -----
        doc_target_lo, doc_target_hi = task.doc_exit_target_band
        doc_target = 0.5 * (doc_target_lo + doc_target_hi)
        doc_err = doc_target - obs["doc_exit_pct"]   # +ve = need more fuel
        # Deadband
        if abs(doc_err) < cfg.doc_deadband_pct:
            doc_err_eff = 0.0
        else:
            doc_err_eff = doc_err

        loop.fuel_integral += doc_err_eff * cfg.decision_interval_min
        # Anti-windup: cap integral so it can't run away.
        loop.fuel_integral = max(-200.0, min(200.0, loop.fuel_integral))

        fuel_pi = (cfg.fuel_kp * doc_err_eff
                   + cfg.fuel_ki * loop.fuel_integral)
        fuel_target = loop.pc_fuel_power + fuel_pi

        # ----- safety handover: squeeze fuel ceiling near upper soft band -----
        soft_lo, soft_hi = task.t_pc_soft_band
        upper_safety_threshold = soft_hi - cfg.safety_band_c
        t_pc = obs["t_pc"]
        if t_pc > upper_safety_threshold:
            # Linearly squeeze a fuel ceiling. Inside the safety band the
            # ceiling drops from current toward 0.6×current as t_pc → soft_hi.
            squeeze_frac = min(1.0, (t_pc - upper_safety_threshold)
                                    / max(cfg.safety_band_c, 1e-9))
            ceiling = loop.pc_fuel_power * (1.0 - 0.4 * squeeze_frac)
            fuel_target = min(fuel_target, ceiling)

        # ----- sparse intervention: feedforward on incoming ramp -----
        if schedule.is_ramp_starting_within(sim_time_min, cfg.feedforward_lookahead_min):
            # Anticipate the load change — bump fuel before the feed
            # ramp actually arrives. This is the imitation-worthy moment.
            fuel_target += cfg.feedforward_bump_gj_h

        # ----- rate limit + noise + commit (fuel) -----
        delta_fuel = fuel_target - loop.pc_fuel_power
        delta_fuel = max(-cfg.fuel_rate_limit_gj_h,
                         min(cfg.fuel_rate_limit_gj_h, delta_fuel))
        loop.pc_fuel_power += delta_fuel + self._noise_pc_fuel()
        # Anti-windup: hold the operator's *committed* setpoint inside the
        # envelope. Otherwise the integral drifts beyond physical bounds
        # while the env clamps silently — the operator effectively forgets
        # what it asked for. The envelope's lo/hi values are themselves
        # the ceiling on what the operator should commit to.
        if self._envelope is not None:
            lo, hi = self._envelope.pc_fuel_power
            if loop.pc_fuel_power > hi or loop.pc_fuel_power < lo:
                clamped = max(lo, min(hi, loop.pc_fuel_power))
                # Back out the integral contribution responsible for the
                # excursion. This is conditional integration — only
                # apply the integral if it would not drive into the rail.
                excess = loop.pc_fuel_power - clamped
                loop.fuel_integral -= excess / max(cfg.fuel_ki, 1e-9)
                loop.pc_fuel_power = clamped

        # ----- T → fan (inner loop) -----
        soft_mid = 0.5 * (soft_lo + soft_hi)
        t_err = t_pc - soft_mid     # +ve = too hot, need more fan
        if abs(t_err) < cfg.t_deadband_c:
            t_err_eff = 0.0
        else:
            t_err_eff = t_err
        loop.fan_integral += t_err_eff * cfg.decision_interval_min
        loop.fan_integral = max(-500.0, min(500.0, loop.fan_integral))

        fan_pi = cfg.fan_kp * t_err_eff + cfg.fan_ki * loop.fan_integral
        delta_fan = fan_pi
        delta_fan = max(-cfg.fan_rate_limit_pct,
                        min(cfg.fan_rate_limit_pct, delta_fan))
        loop.fan_speed += delta_fan + self._noise_fan()
        # Anti-windup for fan (mirrors the fuel block above).
        if self._envelope is not None:
            lo, hi = self._envelope.fan_speed
            if loop.fan_speed > hi or loop.fan_speed < lo:
                clamped = max(lo, min(hi, loop.fan_speed))
                excess = loop.fan_speed - clamped
                loop.fan_integral -= excess / max(cfg.fan_ki, 1e-9)
                loop.fan_speed = clamped

    # ------------------------------------------------------------------
    # accept_or_override — the suggestion-loop interface from the brief
    # ------------------------------------------------------------------

    def accept_or_override(
        self,
        observation: dict,
        schedule: Schedule,
        sim_time_min: float,
        suggested_action: dict,
    ) -> tuple[dict, bool]:
        """Operator decides whether to accept a suggested action.

        This is the **human-in-the-loop interface** described in the
        brief: the agent suggests a control action, the operator
        accepts (returns the suggestion) or overrides (returns their
        own preferred action). The student trains a policy whose
        suggestions converge toward acceptance — that's the alignment
        loop.

        Importantly, this interface does *not* require the operator to
        be optimising any coherent ``J``. The operator just decides
        whether the suggestion is close enough to what they would do
        AND not violating safety. Behaviour-cloning of (state, suggestion,
        accepted) tuples works whether or not the operator is an
        optimiser.

        Returns ``(committed_action, accepted)``. Whichever is committed
        is what the env should be stepped with.
        """
        own = self.act(observation, schedule, sim_time_min)
        cfg = self.config

        sug_fuel = float(suggested_action.get("pc_fuel_power", own["pc_fuel_power"]))
        sug_fan = float(suggested_action.get("fan_speed", own["fan_speed"]))

        ok_fuel = abs(sug_fuel - own["pc_fuel_power"]) <= cfg.accept_fuel_tol_gj_h
        ok_fan = abs(sug_fan - own["fan_speed"]) <= cfg.accept_fan_tol_pct

        # Safety override: if t_pc is in the upper soft-band danger zone,
        # reject any suggested *increase* in fuel — same handover logic
        # as the operator's own PI loop. Mirrors how a real operator
        # would refuse a risky suggestion regardless of how close it
        # was to their own desired action.
        soft_hi = self.task.t_pc_soft_band[1]
        in_safety_zone = float(observation["t_pc"]) > soft_hi - cfg.safety_band_c
        ok_safety = not (in_safety_zone and sug_fuel > own["pc_fuel_power"])

        accepted = ok_fuel and ok_fan and ok_safety
        committed = dict(suggested_action) if accepted else dict(own)
        # Material flow always comes from the schedule, regardless.
        committed["material_flow"] = own["material_flow"]
        return committed, accepted

    # ------------------------------------------------------------------
    # preference — pairwise comparison oracle
    # ------------------------------------------------------------------

    def preference(
        self,
        trajectory_a: list[dict],
        trajectory_b: list[dict],
    ) -> int:
        """Pairwise preference between two trajectories.

        Returns ``+1`` if ``trajectory_b`` is preferred, ``-1`` if
        ``trajectory_a`` is preferred, ``0`` if indifferent.

        Implementation uses the persona's *private* objective to score
        each trajectory. In the shipped package the student doesn't see
        ``OperatorConfig.private_objective`` directly — they only see
        the comparison outputs. This makes preference learning a
        genuine inference problem (recover the private weights from
        observed pairwise judgments) instead of a lookup.

        Each ``trajectory`` is a list of ``{"observation": obs,
        "action": action}`` dicts — the same shape one would build by
        recording ``env.step`` outputs. We recompute task metrics from
        each step to score under the operator's private weights.

        Note this interface does not require the operator's ACTIONS to
        be optimal — only that the operator can *compare* outcomes.
        Real operators are typically much better at "is A better than
        B?" than at producing optimal actions.
        """
        score_a = self._score_trajectory(trajectory_a)
        score_b = self._score_trajectory(trajectory_b)
        if abs(score_a - score_b) < self.config.preference_indifference_margin:
            return 0
        # Lower cost = preferred. Return +1 if b is better than a.
        return +1 if score_b < score_a else -1

    def _score_trajectory(self, trajectory: list[dict]) -> float:
        """Aggregate per-step cost under the persona's private objective."""
        total = 0.0
        for step in trajectory:
            obs = step["observation"]
            action = step["action"]
            metrics = score_step(
                self.task,
                t_pc=float(obs["t_pc"]),
                doc_exit_pct=float(obs["doc_exit_pct"]),
                pc_fuel_power=float(action["pc_fuel_power"]),
                material_flow=float(action["material_flow"]),
            )
            total += self.config.private_objective.cost(metrics)
        return total

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _noise_pc_fuel(self) -> float:
        if self._envelope is None:
            return 0.0
        lo, hi = self._envelope.pc_fuel_power
        return float(self._rng.normal(0.0, self.config.action_noise_sigma_frac
                                      * (hi - lo)))

    def _noise_fan(self) -> float:
        if self._envelope is None:
            return 0.0
        lo, hi = self._envelope.fan_speed
        return float(self._rng.normal(0.0, self.config.action_noise_sigma_frac
                                      * (hi - lo)))


# =============================================================================
# Personas
# =============================================================================

# Three OperatorConfig presets that embody DIFFERENT trade-offs between
# fuel cost, DoC tracking, and temperature stability. The whole point of
# shipping multiple personas is so that the demonstration set contains
# *preference disagreement* — different personas take different actions in
# the same observation. Without that disagreement an inverse-RL / preference
# learner has nothing to fit ``w`` against.
#
# The personas are distinguishable by their tuning, not by their
# control structure (still PI + safety + feedforward). An imitation learner
# trained on persona A's demos will produce A's behaviour; a preference
# learner trained on the union should be able to recover *which trade-off*
# each persona implements.

PERSONAS: dict[str, "OperatorConfig"] = {
    # Conservative operator: low gains, wide deadbands, slower decisions.
    # Stays well clear of the upper soft band; tolerates DoC undershoot
    # to keep T well within hard limits. Reveals a preference for safety
    # over yield. The PI gains are an *imperfect proxy* for that
    # underlying preference — the private_objective is the actual
    # latent utility the student is meant to recover from comparisons.
    "cautious": OperatorConfig(
        fuel_kp=0.8, fuel_ki=0.02,
        fan_kp=0.4, fan_ki=0.01,
        decision_interval_min=20.0,
        doc_deadband_pct=1.5, t_deadband_c=5.0,
        fuel_rate_limit_gj_h=6.0, fan_rate_limit_pct=3.0,
        safety_band_c=20.0,             # squeezes fuel earlier
        feedforward_bump_gj_h=4.0,      # smaller anticipatory bump
        action_noise_sigma_frac=0.015,
        private_objective=Objective(
            w_specific_fuel=0.5,
            w_doc_error=0.3,
            w_soft_violation=2.0,        # safety-conscious
            w_hard_violation=200.0,
            name="cautious_private",
        ),
    ),
    # Aggressive operator: high gains, tight deadbands, hot setpoint.
    # Pushes for DoC at the cost of T flirting with the upper limit.
    # Reveals a preference for yield over safety margin.
    "aggressive": OperatorConfig(
        fuel_kp=2.5, fuel_ki=0.10,
        fan_kp=0.9, fan_ki=0.04,
        decision_interval_min=10.0,
        doc_deadband_pct=0.2, t_deadband_c=1.5,
        fuel_rate_limit_gj_h=15.0, fan_rate_limit_pct=8.0,
        safety_band_c=5.0,              # lets T get closer to upper soft
        feedforward_bump_gj_h=12.0,     # bigger anticipatory bump
        action_noise_sigma_frac=0.025,
        private_objective=Objective(
            w_specific_fuel=0.5,
            w_doc_error=2.0,             # yield-conscious
            w_soft_violation=0.1,
            w_hard_violation=100.0,
            name="aggressive_private",
        ),
    ),
    # Balanced — middle of the road; private objective is the public default.
    "balanced": OperatorConfig(
        private_objective=Objective(name="balanced_private"),
    ),
}


def make_operator(persona: str, *, task: ControlTask | None = None,
                  envelope_for_noise=None, seed: int = 0) -> "ReferenceOperator":
    """Construct a :class:`ReferenceOperator` for one of the named personas."""
    if persona not in PERSONAS:
        raise KeyError(f"unknown persona {persona!r}; "
                       f"available: {sorted(PERSONAS)}")
    return ReferenceOperator(
        task=task, config=PERSONAS[persona],
        envelope_for_noise=envelope_for_noise, seed=seed,
    )
