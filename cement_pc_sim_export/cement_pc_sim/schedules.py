"""Exogenous material-flow schedules.

The operator doesn't choose ``material_flow`` — it comes from upstream
production scheduling. We ship three schedules that span the kinds of
disturbance the student's controller will see:

* :func:`schedule_steady` — constant feed for a baseline reference.
* :func:`schedule_daily_cycle` — three 8-hour blocks at different feed
  levels, mimicking shift-pattern load changes.
* :func:`schedule_ramps` — staircase ramps with 30-min transitions,
  designed to stress the operator's feedforward intervention logic.

Each schedule is just a callable ``(sim_time_min: float) -> float`` that
returns ``material_flow`` (t/h). They expose a ``ramp_starts`` list so
that the reference operator can look ahead for sparse intervention
opportunities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Schedule:
    """A piecewise-constant material-flow schedule.

    ``waypoints`` is a list of ``(t_min, flow_t_per_h)`` tuples in
    ascending time order. Between waypoints, flow is held at the previous
    value; at and after the last waypoint, flow holds at its final value.

    Adjacent waypoints with different flows are *ramps* — entries appear
    in ``ramp_starts`` so the operator can anticipate them. A ramp's
    duration is the gap between the start and the next waypoint with a
    different value (typically 0 for a step, or e.g. 30 min for a
    transition).

    Schedules are deterministic — no randomness, no time-of-day quirks.
    Designed to be cheap to query and easy to plot.
    """

    name: str
    waypoints: list[tuple[float, float]]
    duration_min: float
    ramp_starts: list[float] = field(default_factory=list)

    def __call__(self, sim_time_min: float) -> float:
        # Find the latest waypoint with t <= sim_time_min
        flow = self.waypoints[0][1]
        for t, f in self.waypoints:
            if t <= sim_time_min:
                flow = f
            else:
                break
        return float(flow)

    def is_ramp_starting_within(self, sim_time_min: float,
                                lookahead_min: float) -> bool:
        """True iff a ramp begins in ``[sim_time_min, sim_time_min + lookahead_min]``."""
        for ts in self.ramp_starts:
            if sim_time_min <= ts <= sim_time_min + lookahead_min:
                return True
        return False


def schedule_steady(flow: float = 130.0, duration_min: float = 24 * 60.0) -> Schedule:
    """Constant feed for ``duration_min``. Default 130 t/h matches the
    plant median operation."""
    return Schedule(
        name="steady",
        waypoints=[(0.0, flow)],
        duration_min=duration_min,
    )


def schedule_daily_cycle(low: float = 110.0, mid: float = 130.0,
                         high: float = 150.0,
                         block_min: float = 8 * 60.0) -> Schedule:
    """Three blocks ``low → mid → high`` with step transitions.

    Default block duration is 8 sim-hours, total schedule 24 sim-hours —
    one full simulated day of shift-pattern operation.
    """
    waypoints = [
        (0.0,            mid),
        (block_min,      low),
        (2 * block_min,  high),
    ]
    return Schedule(
        name="daily_cycle",
        waypoints=waypoints,
        duration_min=3 * block_min,
        ramp_starts=[block_min, 2 * block_min],
    )


def schedule_ramps(low: float = 105.0, high: float = 160.0,
                   ramp_min: float = 30.0,
                   hold_min: float = 90.0,
                   n_cycles: int = 3) -> Schedule:
    """Staircase: hold low → ramp up → hold high → ramp down → repeat.

    Ramps are linearised by inserting two waypoints close together (the
    operator queries the schedule at discrete sim-times so a true linear
    ramp would require many waypoints; for our purposes a step at the
    midpoint of the ramp suffices for ``__call__``, but the ``ramp_starts``
    list still flags the *start* of the ramp transition so the operator
    can feedforward).
    """
    waypoints: list[tuple[float, float]] = []
    ramp_starts: list[float] = []
    t = 0.0
    flow = low
    waypoints.append((t, flow))
    for _ in range(n_cycles):
        # Hold at current
        t += hold_min
        # Ramp up start
        ramp_starts.append(t)
        t += ramp_min
        flow = high
        waypoints.append((t, flow))
        # Hold at high
        t += hold_min
        # Ramp down start
        ramp_starts.append(t)
        t += ramp_min
        flow = low
        waypoints.append((t, flow))
    return Schedule(
        name="ramps",
        waypoints=waypoints,
        duration_min=t,
        ramp_starts=ramp_starts,
    )


# Registry — used by generate_demos.py to iterate over the shipped set.
SHIPPED_SCHEDULES: dict[str, Callable[[], Schedule]] = {
    "steady":       schedule_steady,
    "daily_cycle":  schedule_daily_cycle,
    "ramps":        schedule_ramps,
}
