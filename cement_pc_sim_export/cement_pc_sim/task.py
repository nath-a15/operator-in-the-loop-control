"""The reference control task shipped with the simulator.

This is the *named problem statement* the simulator is wrapped around. We
ship it because a pure ODE doesn't give a student a target — we frame the
control problem in the way we frame recommender tasks at Carbon Re, then
let them design objectives, preferences, and learners on top.

What the task says:

* **Objective**: minimise specific PC fuel consumption (GJ per tonne of
  meal calcined) — the primary KPI for precalciner energy efficiency.
* **Soft constraint**: keep ``t_pc`` inside a comfortable band
  ``[845, 895] °C`` and ``doc_exit_pct`` inside ``[90, 95] %``.
* **Hard constraint**: never violate ``t_pc ∈ [820, 905] °C`` —
  refractory damage above the upper limit, undercalcination below the
  lower limit.
* **Disturbance**: ``material_flow`` is treated as exogenous (set by an
  upstream production schedule). The student's controller chooses
  ``pc_fuel_power`` and ``fan_speed`` in response.

What we don't ship: a reward, preference labels, an objective weight
between fuel cost and DoC error. Those are research-design decisions for
the student.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ControlTask(BaseModel):
    """Declarative task spec — no learning code, just the problem statement.

    Defaults are calibrated to MOK plant steady-state operation
    (refit_steady_state.py): ~873 °C, ~88 % DoC at ~130 t/h feed.
    Bands centred on the plant's observed range.
    """

    doc_exit_target_band: tuple[float, float] = (85.0, 92.0)   # %
    t_pc_hard_limits:     tuple[float, float] = (840.0, 905.0)  # °C
    t_pc_soft_band:       tuple[float, float] = (860.0, 890.0)  # °C
    specific_fuel_units: str = "GJ/t"

    def is_hard_violation(self, t_pc: float) -> bool:
        """True if ``t_pc`` is outside the hard refractory limits."""
        lo, hi = self.t_pc_hard_limits
        return t_pc < lo or t_pc > hi


class TaskMetrics(BaseModel):
    """Per-step task observables. The student aggregates these into
    whatever loss / preference / reward they choose.
    """

    specific_fuel_gj_per_t: float
    doc_error_pct: float = Field(description="signed: positive = above band, negative = below")
    t_pc_soft_slack_lower: float = Field(description="t_pc - soft_band_low; negative = below soft band")
    t_pc_soft_slack_upper: float = Field(description="soft_band_high - t_pc; negative = above soft band")
    hard_violation: bool


def score_step(task: ControlTask, *, t_pc: float, doc_exit_pct: float,
               pc_fuel_power: float, material_flow: float) -> TaskMetrics:
    """Compute task observables for one step.

    All in physical units; the student decides what to do with them.
    ``specific_fuel_gj_per_t`` divides by the *calcined* portion of the
    meal flow, so it captures both the fuel input and the output yield in
    a single number (lower is better when DoC is at target).
    """
    soft_lo, soft_hi = task.t_pc_soft_band
    band_lo, band_hi = task.doc_exit_target_band

    calcined_t_per_h = material_flow * (doc_exit_pct / 100.0)
    if calcined_t_per_h > 0:
        specific_fuel = pc_fuel_power / calcined_t_per_h
    else:
        specific_fuel = float("inf")

    if doc_exit_pct < band_lo:
        doc_err = doc_exit_pct - band_lo  # negative
    elif doc_exit_pct > band_hi:
        doc_err = doc_exit_pct - band_hi  # positive
    else:
        doc_err = 0.0

    return TaskMetrics(
        specific_fuel_gj_per_t=specific_fuel,
        doc_error_pct=doc_err,
        t_pc_soft_slack_lower=t_pc - soft_lo,
        t_pc_soft_slack_upper=soft_hi - t_pc,
        hard_violation=task.is_hard_violation(t_pc),
    )


class Objective(BaseModel):
    """A *candidate* scalar objective ``J = Σ wᵢ Jᵢ`` over per-step task metrics.

    Status: hypothesis, not ground truth
    ------------------------------------
    Real industrial operators often follow procedures, habit, or implicit
    constraints rather than maximising any coherent ``J(w)``. Inverse-RL
    methods that assume optimality will silently fit *some* ``w`` to any
    behaviour, including non-optimising behaviour — the math works even
    when the assumption doesn't.

    Treat ``Objective`` as **one candidate hypothesis the student should
    evaluate, not as ground truth**. Reasonable uses:

    - Generate a reward signal for an RL baseline ("how well can a
      J-maximiser do, given some weights?").
    - Score trajectories for comparison ("is policy A better than B
      *under this candidate w*?").
    - Diagnose whether observed operator actions actually look like
      J-optimisation. If a fitted ``w`` produces actions that
      systematically differ from observed operator behaviour, the
      operator probably isn't optimising any ``J(w)`` at all.

    For workflows where this critique bites, the package provides two
    interfaces that don't require the operator to be a J-optimiser:

    - ``ReferenceOperator.accept_or_override`` — suggestion loop.
    - ``ReferenceOperator.preference`` — pairwise comparison oracle.

    Both are honest about the operator being a rule-follower. The
    student can build behaviour-cloning, preference-based RL, or
    constraint-learning methods against them without ever assuming a
    coherent objective.

    All sub-objectives are *costs* (smaller is better). ``score``
    returns ``-J`` so it can be used directly as a reward.
    """

    # Each weight is the cost per unit of the corresponding metric, in
    # whatever units that metric exposes. They are NOT normalised — the
    # student should expect to rescale before using them as a reward.
    w_specific_fuel:  float = 1.0     # cost per (GJ / t calcined)
    w_doc_error:      float = 0.5     # cost per (% DoC outside target band)
    w_soft_violation: float = 0.2     # cost per (°C outside soft T band)
    w_hard_violation: float = 100.0   # near-prohibitive — refractory damage
    name: str = "default"

    def cost(self, metrics: TaskMetrics) -> float:
        """Aggregate metrics into a single scalar cost (lower is better)."""
        soft_violation = max(0.0, -metrics.t_pc_soft_slack_lower) \
            + max(0.0, -metrics.t_pc_soft_slack_upper)
        return (self.w_specific_fuel * metrics.specific_fuel_gj_per_t
                + self.w_doc_error * abs(metrics.doc_error_pct)
                + self.w_soft_violation * soft_violation
                + self.w_hard_violation * float(metrics.hard_violation))

    def score(self, metrics: TaskMetrics) -> float:
        """Reward form: ``-cost`` so larger is better."""
        return -self.cost(metrics)

    def aggregate(self, metrics_iter) -> float:
        """Sum cost over an iterable of TaskMetrics — total trajectory cost
        under this candidate `w`.

        Use this to compare two trajectories under the same candidate
        objective: ``self.aggregate(traj_A) < self.aggregate(traj_B)``
        means A is preferred under `w`.
        """
        return float(sum(self.cost(m) for m in metrics_iter))

    def decompose(self, metrics: TaskMetrics) -> dict[str, float]:
        """Per-component contributions to the cost — for inverse-RL inspection.

        Returns ``{"specific_fuel": w·J, "doc_error": w·J, ...}``. The sum
        equals ``self.cost(metrics)``. Useful for the student's preference
        learner to see which sub-objective is binding at each step.
        """
        soft_violation = max(0.0, -metrics.t_pc_soft_slack_lower) \
            + max(0.0, -metrics.t_pc_soft_slack_upper)
        return {
            "specific_fuel":  self.w_specific_fuel * metrics.specific_fuel_gj_per_t,
            "doc_error":      self.w_doc_error * abs(metrics.doc_error_pct),
            "soft_violation": self.w_soft_violation * soft_violation,
            "hard_violation": self.w_hard_violation * float(metrics.hard_violation),
        }


# Reference setpoint — ProcessEnv.reset() defaults to the steady state at
# this operating point. Calibrated empirically: with the shipped
# parameters and the lifted fuel cap, this nominal sits inside the hard
# refractory limits and just inside the lower DoC target band, leaving
# room for the student's controller to push toward higher DoC without
# running too cold or too hot.
#
# Steady state at this operating point (12 sim-h warm-up): t_pc ≈ 887 °C,
# doc_exit ≈ 89.6 %. Slightly under the DoC target band's lower bound by
# design — so the *task* is non-trivial from step zero.
NOMINAL_OPERATING_POINT: dict[str, float] = {
    "material_flow": 130.0,
    "pc_fuel_power": 110.0,
    "fan_speed": 83.0,
}
