"""Tests for the reference operator + demonstration generation.

Two contracts:

1. **Operator behaviour invariants**: the operator obeys decision
   intervals, deadbands, and rate limits — these are what make the
   trajectories *behaviourally interesting* (i.e. distinguishable from a
   pure PI controller). If a refactor accidentally turns the operator
   into a tight controller, imitation learners trained on its
   trajectories will overfit and the student loses the dataset's value.

2. **Demonstration reproducibility**: re-running ``generate_demos.py``
   with the shipped seed produces *bitwise identical* trajectories to
   the parquet files checked into ``demonstrations/``. If a physics or
   operator change breaks this, CI fails and the author has to
   regenerate the parquets deliberately.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cement_pc_sim.envelope import Envelope
from cement_pc_sim._internal.generate_demos import (
    DEMOS_DIR,
    run_one,
)
from cement_pc_sim.operator import (
    PERSONAS,
    OperatorConfig,
    ReferenceOperator,
    make_operator,
)
from cement_pc_sim.process_env import ProcessEnv
from cement_pc_sim.schedules import (
    SHIPPED_SCHEDULES,
    schedule_steady,
)
from cement_pc_sim.task import ControlTask


# ---------------------------------------------------------------------------
# operator behaviour invariants
# ---------------------------------------------------------------------------


class TestOperatorInvariants:
    def _stepped_actions(self, n_steps: int = 20,
                         decision_interval_min: float = 15.0,
                         seed: int = 0,
                         with_noise: bool = True) -> list[dict]:
        env = ProcessEnv()
        op = ReferenceOperator(
            config=OperatorConfig(decision_interval_min=decision_interval_min),
            envelope_for_noise=Envelope() if with_noise else None,
            seed=seed,
        )
        obs = env.reset()
        sched = schedule_steady()
        actions = []
        for i in range(n_steps):
            t = float(i * env.config.dt_mins)
            a = op.act(obs, sched, t)
            actions.append(dict(a))
            obs, _ = env.step(a)
        return actions

    def test_action_holds_between_decisions(self):
        # With a 15-min decision interval and dt=5min, the operator
        # should commit a new fuel/fan setpoint every 3 steps. In
        # between, fuel and fan must be held *exactly* constant (no
        # overlay should leak per-step jitter).
        actions = self._stepped_actions(n_steps=12,
                                        decision_interval_min=15.0)
        # Decisions happen at steps 0, 3, 6, 9 (sim_time 0, 15, 30, 45).
        # Steps 1, 2 must equal step 0; steps 4, 5 must equal step 3; etc.
        for base in (0, 3, 6, 9):
            for off in (1, 2):
                idx = base + off
                assert actions[idx]["pc_fuel_power"] == actions[base]["pc_fuel_power"]
                assert actions[idx]["fan_speed"] == actions[base]["fan_speed"]

    def test_rate_limit_respected_between_decisions(self):
        # The committed action's per-decision change must not exceed the
        # configured rate limit.
        cfg = OperatorConfig(fuel_rate_limit_gj_h=10.0,
                             fan_rate_limit_pct=5.0,
                             action_noise_sigma_frac=0.0)  # noise off so rate limit is exact
        env = ProcessEnv()
        op = ReferenceOperator(config=cfg)
        obs = env.reset()
        sched = schedule_steady()
        prev_fuel: float | None = None
        prev_fan: float | None = None
        # Sample at decision boundaries: every 3 steps for 30 steps.
        for i in range(0, 30, 3):
            t = float(i * env.config.dt_mins)
            a = op.act(obs, sched, t)
            if prev_fuel is not None:
                assert abs(a["pc_fuel_power"] - prev_fuel) <= cfg.fuel_rate_limit_gj_h + 1e-9
                assert abs(a["fan_speed"] - prev_fan) <= cfg.fan_rate_limit_pct + 1e-9
            prev_fuel = a["pc_fuel_power"]
            prev_fan = a["fan_speed"]
            obs, _ = env.step(a)

    def test_noise_is_seeded(self):
        # Running the operator twice with the same seed must produce
        # identical action sequences (otherwise demos are not reproducible).
        a1 = self._stepped_actions(n_steps=15, seed=42)
        a2 = self._stepped_actions(n_steps=15, seed=42)
        for x, y in zip(a1, a2):
            assert x == y

    def test_different_seeds_produce_different_actions(self):
        a1 = self._stepped_actions(n_steps=15, seed=1)
        a2 = self._stepped_actions(n_steps=15, seed=2)
        # We don't assert *every* action differs (decision intervals can
        # mask noise) — just that the sequences aren't identical.
        assert a1 != a2

    def test_material_flow_follows_schedule(self):
        # The operator must NOT touch material_flow — it's exogenous.
        env = ProcessEnv()
        op = ReferenceOperator()
        obs = env.reset()
        sched = schedule_steady(flow=175.0)
        for i in range(5):
            t = float(i * env.config.dt_mins)
            a = op.act(obs, sched, t)
            assert a["material_flow"] == pytest.approx(175.0)
            obs, _ = env.step(a)


# ---------------------------------------------------------------------------
# demonstration reproducibility
# ---------------------------------------------------------------------------


class TestDemoReproducibility:
    """The shipped parquet files are the contract. Re-generating with the
    same seed must produce bitwise-identical results.
    """

    @pytest.mark.parametrize("persona", list(PERSONAS.keys()))
    @pytest.mark.parametrize("schedule_name", list(SHIPPED_SCHEDULES.keys()))
    def test_regeneration_matches_checked_in_parquet(self, persona, schedule_name):
        path = DEMOS_DIR / f"{persona}__{schedule_name}.parquet"
        assert path.exists(), f"missing demo file: {path}"
        expected = pd.read_parquet(path)

        regenerated = run_one(SHIPPED_SCHEDULES[schedule_name](), persona, seed=0)

        # Same shape
        assert len(regenerated) == len(expected)
        assert list(regenerated.columns) == list(expected.columns)

        # Numerical equality on all numeric columns. We don't insist on
        # bit-perfect equality because numpy/pandas versions can differ
        # at 1-ULP level across environments — but anything looser than
        # ``rtol=1e-12`` would mask real physics regressions.
        from pandas.api.types import is_bool_dtype, is_numeric_dtype
        for col in expected.columns:
            if is_bool_dtype(expected[col]):
                assert (regenerated[col].values == expected[col].values).all(), (
                    f"{persona}/{schedule_name}: column {col} differs"
                )
            elif not is_numeric_dtype(expected[col]):
                # String / categorical / arrow columns — equality only.
                assert (regenerated[col].astype(str).values
                        == expected[col].astype(str).values).all(), (
                    f"{persona}/{schedule_name}: column {col} differs"
                )
            else:
                pd.testing.assert_series_equal(
                    regenerated[col].astype(float).reset_index(drop=True),
                    expected[col].astype(float).reset_index(drop=True),
                    check_names=False,
                    check_exact=False,
                    rtol=1e-12,
                    atol=1e-12,
                )


# ---------------------------------------------------------------------------
# Demos contain the structure we promised
# ---------------------------------------------------------------------------


class TestDemoStructure:
    """Spot-check the shipped demos look like what we said in the README:
    not a constant trace, has variation we expect from the schedule, etc.
    """

    @pytest.mark.parametrize("schedule_name,expected_rows", [
        ("steady",       288),  # 24h × 12 steps/h
        ("daily_cycle",  288),
        ("ramps",        144),  # 12h × 12 steps/h
    ])
    @pytest.mark.parametrize("persona", list(PERSONAS.keys()))
    def test_demo_has_expected_row_count(self, persona, schedule_name, expected_rows):
        path = DEMOS_DIR / f"{persona}__{schedule_name}.parquet"
        df = pd.read_parquet(path)
        assert len(df) == expected_rows

    def test_daily_cycle_shows_three_distinct_feed_levels(self):
        df = pd.read_parquet(DEMOS_DIR / "balanced__daily_cycle.parquet")
        unique_flows = set(round(x, 1) for x in df["action_material_flow"].unique())
        assert len(unique_flows) >= 3

    def test_ramps_shows_intermediate_feed_changes(self):
        df = pd.read_parquet(DEMOS_DIR / "balanced__ramps.parquet")
        # Plant-realistic ramps (~105–160 t/h) give std around 25 t/h.
        assert df["action_material_flow"].std() > 15.0

    def test_personas_disagree(self):
        """The whole point of multiple personas: they take *different* actions
        in the same observation. If aggressive and cautious produce identical
        action traces, preference learning has no signal to recover.
        """
        # Use the daily_cycle schedule — it has step disturbances that
        # personas should respond to differently in the early phase.
        a = pd.read_parquet(DEMOS_DIR / "aggressive__daily_cycle.parquet")
        c = pd.read_parquet(DEMOS_DIR / "cautious__daily_cycle.parquet")
        # Compare action traces over the first hour (12 steps) where
        # personas haven't yet been pulled to the same envelope cap.
        a_fuel = a["action_pc_fuel_power"].iloc[:12].values
        c_fuel = c["action_pc_fuel_power"].iloc[:12].values
        # At least some non-trivial difference — we don't impose a tight
        # threshold because "different" can show up as gain, deadband,
        # or rate-limit divergence.
        assert ((a_fuel - c_fuel) ** 2).mean() ** 0.5 > 1.0, (
            "Cautious and aggressive personas produce nearly identical actions "
            "— preference learning has no signal."
        )
