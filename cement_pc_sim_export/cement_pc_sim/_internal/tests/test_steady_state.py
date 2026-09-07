"""Tests for the steady-state table and lookup."""

from __future__ import annotations

import time

import numpy as np
import pytest

from cement_pc_sim.process_env import (
    ProcessEnv,
    default_config,
)
from cement_pc_sim._internal.steady_state import (
    DEFAULT_GRID,
    STATE_KEYS,
    _bracket,
    default_table,
    lookup_steady_state,
    trilinear_interp,
)
from cement_pc_sim.task import NOMINAL_OPERATING_POINT


# ---------------------------------------------------------------------------
# bracket
# ---------------------------------------------------------------------------


class TestBracket:
    def test_inside_axis(self):
        axis = [0.0, 1.0, 2.0, 3.0]
        i_lo, i_hi, t = _bracket(axis, 1.5)
        assert (i_lo, i_hi) == (1, 2)
        assert t == pytest.approx(0.5)

    def test_at_grid_point(self):
        # Hits the boundary of the first cell — bracket returns the *first*
        # cell containing the value, with t at the high end.
        axis = [0.0, 1.0, 2.0]
        i_lo, i_hi, t = _bracket(axis, 1.0)
        assert (i_lo, i_hi) == (0, 1)
        assert t == pytest.approx(1.0)

    def test_below_axis_clamps_to_lo(self):
        axis = [10.0, 20.0]
        i_lo, i_hi, t = _bracket(axis, 5.0)
        assert (i_lo, i_hi) == (0, 1)
        assert t == 0.0

    def test_above_axis_clamps_to_hi(self):
        axis = [10.0, 20.0]
        i_lo, i_hi, t = _bracket(axis, 25.0)
        assert (i_lo, i_hi) == (0, 1)
        assert t == 1.0


# ---------------------------------------------------------------------------
# default_table
# ---------------------------------------------------------------------------


class TestDefaultTable:
    def test_loads(self):
        t = default_table()
        assert "grid" in t
        assert "states" in t

    def test_grid_matches_default(self):
        t = default_table()
        assert t["grid"]["material_flow"] == DEFAULT_GRID["material_flow"]
        assert t["grid"]["pc_fuel_power"] == DEFAULT_GRID["pc_fuel_power"]
        assert t["grid"]["fan_speed"] == DEFAULT_GRID["fan_speed"]

    def test_state_count_matches_grid(self):
        t = default_table()
        n_m = len(t["grid"]["material_flow"])
        n_q = len(t["grid"]["pc_fuel_power"])
        n_f = len(t["grid"]["fan_speed"])
        assert len(t["states"]) == n_m
        assert all(len(plane) == n_q for plane in t["states"])
        assert all(len(row) == n_f for plane in t["states"] for row in plane)

    def test_each_state_has_all_keys(self):
        t = default_table()
        for plane in t["states"]:
            for row in plane:
                for state in row:
                    assert set(state.keys()) >= set(STATE_KEYS)


# ---------------------------------------------------------------------------
# trilinear_interp
# ---------------------------------------------------------------------------


class TestTrilinearInterp:
    def test_at_grid_point_returns_stored_value(self):
        t = default_table()
        m = t["grid"]["material_flow"][1]
        q = t["grid"]["pc_fuel_power"][2]
        f = t["grid"]["fan_speed"][1]
        stored = t["states"][1][2][1]
        interp = trilinear_interp(t, {"material_flow": m, "pc_fuel_power": q,
                                      "fan_speed": f})
        for k in STATE_KEYS:
            assert interp[k] == pytest.approx(stored[k], abs=1e-9), f"{k} mismatch"

    def test_off_grid_returns_finite(self):
        t = default_table()
        # Halfway between two grid cells in each axis
        m = (t["grid"]["material_flow"][0] + t["grid"]["material_flow"][1]) / 2
        q = (t["grid"]["pc_fuel_power"][1] + t["grid"]["pc_fuel_power"][2]) / 2
        f = (t["grid"]["fan_speed"][1] + t["grid"]["fan_speed"][2]) / 2
        interp = trilinear_interp(t, {"material_flow": m, "pc_fuel_power": q,
                                      "fan_speed": f})
        for k in STATE_KEYS:
            assert np.isfinite(interp[k])


# ---------------------------------------------------------------------------
# lookup_steady_state
# ---------------------------------------------------------------------------


class TestLookupSteadyState:
    def test_returns_state_with_all_keys(self):
        state = lookup_steady_state(default_table(), NOMINAL_OPERATING_POINT,
                                    config=default_config())
        assert set(state.keys()) >= set(STATE_KEYS)
        for k, v in state.items():
            assert np.isfinite(v), f"{k} = {v} is not finite"

    def test_no_refine_matches_pure_interp(self):
        ctrl = {"material_flow": 175.0, "pc_fuel_power": 145.0, "fan_speed": 55.0}
        a = lookup_steady_state(default_table(), ctrl, refine=False)
        b = trilinear_interp(default_table(), ctrl)
        for k in STATE_KEYS:
            assert a[k] == pytest.approx(b[k], abs=1e-9)


# ---------------------------------------------------------------------------
# integration: ProcessEnv.reset uses the table and is fast
# ---------------------------------------------------------------------------


class TestResetUsesTable:
    def test_reset_is_fast(self):
        # The whole point of the table is that reset shouldn't take a 12-h
        # warmup. Empirically the warmup version was ~30 ms; the table
        # version is well under 50 ms — set the bar at 100 ms to leave
        # headroom for slow CI machines.
        env = ProcessEnv()
        # Warm caches: first call loads the table from disk.
        env.reset()
        t0 = time.perf_counter()
        for _ in range(5):
            env.reset()
        elapsed_per = (time.perf_counter() - t0) / 5
        assert elapsed_per < 0.1, (
            f"reset took {elapsed_per*1000:.1f} ms per call (target: <100 ms)"
        )

    def test_reset_at_nominal_lands_in_hard_limits(self):
        env = ProcessEnv()
        obs = env.reset()
        # The nominal operating point should land inside the task hard
        # limits at steady state — otherwise the student will see
        # spurious hard violations from step zero.
        lo, hi = env.task.t_pc_hard_limits
        assert lo <= obs["t_pc"] <= hi, (
            f"reset at nominal gave t_pc={obs['t_pc']:.1f} outside "
            f"hard limits [{lo}, {hi}]"
        )
