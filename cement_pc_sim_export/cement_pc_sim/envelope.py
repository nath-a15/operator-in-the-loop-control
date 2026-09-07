"""Operating envelope for the precalciner ProcessEnv.

The envelope clamps actions to a documented range. Outside this range the
simulator's behaviour is no longer validated by the stability contract, so
silently letting the learner drive into those regions is worse than
clamping with a visible warning.

Clamps are not silent: every clamp event is recorded in
``ProcessEnv.step``'s returned ``info["clamped"]`` dict, and the first
clamp emits a ``warnings.warn``. The student needs to know when their
learner is requesting infeasible actions — *infeasible* and *undesired*
are different and they will need to handle them separately when designing
preferences.
"""

from __future__ import annotations

from pydantic import BaseModel


class Envelope(BaseModel):
    """Per-action clamping ranges (inclusive)."""

    # Envelope bounds chosen ±~30 % around MOK plant operating ranges.
    # Outside these ranges the simulator's calibration is not validated.
    # The pc_fuel cap is set to keep the refitted model out of the
    # refractory-damage region (T_pc > 1100 °C); above ~140 GJ/h the
    # refitted model's response to fuel is steep enough that it can clamp.
    material_flow: tuple[float, float] = (90.0, 180.0)      # t/h
    pc_fuel_power: tuple[float, float] = (50.0, 140.0)      # GJ/h
    fan_speed: tuple[float, float] = (50.0, 100.0)          # %


def clamp_action(action: dict[str, float], envelope: Envelope) -> tuple[dict[str, float], dict[str, bool]]:
    """Return ``(clamped_action, clamp_record)``.

    ``clamp_record`` maps each envelope key to ``True`` iff the requested
    value was outside the range and was clipped to a boundary.
    """
    out: dict[str, float] = dict(action)
    record: dict[str, bool] = {}
    for key in ("material_flow", "pc_fuel_power", "fan_speed"):
        if key not in action:
            continue
        lo, hi = getattr(envelope, key)
        v = float(action[key])
        clamped = v
        if v < lo:
            clamped = lo
        elif v > hi:
            clamped = hi
        out[key] = clamped
        record[key] = clamped != v
    return out, record
