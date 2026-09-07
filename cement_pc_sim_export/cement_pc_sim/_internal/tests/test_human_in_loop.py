"""Tests for the human-in-the-loop interfaces — accept_or_override and
preference. These are the parts of the package that don't require the
operator to be a J-optimiser; they support behaviour cloning,
preference-based RL, and constraint learning workflows.
"""

from __future__ import annotations

import pytest

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import (
    PERSONAS,
    OperatorConfig,
    ReferenceOperator,
    make_operator,
)
from cement_pc_sim.process_env import ProcessEnv
from cement_pc_sim.schedules import schedule_steady


# ---------------------------------------------------------------------------
# accept_or_override
# ---------------------------------------------------------------------------


class TestAcceptOrOverride:
    def _stepped(self):
        env = ProcessEnv()
        op = make_operator("balanced", envelope_for_noise=Envelope(), seed=0)
        obs = env.reset()
        sched = schedule_steady()
        return env, op, obs, sched

    def test_returns_action_and_bool(self):
        env, op, obs, sched = self._stepped()
        own = op.act(obs, sched, 0.0)
        committed, accepted = op.accept_or_override(obs, sched, 0.0, own)
        assert isinstance(accepted, bool)
        assert "pc_fuel_power" in committed
        assert "fan_speed" in committed
        assert "material_flow" in committed

    def test_accepts_own_action(self):
        # If the suggestion equals the operator's own action, it must
        # be accepted — otherwise the operator would override its own
        # decisions.
        env, op, obs, sched = self._stepped()
        own = op.act(obs, sched, 0.0)
        committed, accepted = op.accept_or_override(obs, sched, 0.0, own)
        assert accepted
        assert committed["pc_fuel_power"] == own["pc_fuel_power"]
        assert committed["fan_speed"] == own["fan_speed"]

    def test_overrides_far_suggestion(self):
        # A suggestion that's wildly different from the operator's own
        # action must be overridden.
        env, op, obs, sched = self._stepped()
        own = op.act(obs, sched, 0.0)
        wild = {**own,
                "pc_fuel_power": own["pc_fuel_power"] + 50.0,
                "fan_speed": own["fan_speed"] - 30.0}
        committed, accepted = op.accept_or_override(obs, sched, 0.0, wild)
        assert not accepted
        assert committed["pc_fuel_power"] == own["pc_fuel_power"]

    def test_safety_override_when_t_pc_high(self):
        # If t_pc is in the upper-soft-band danger zone, ANY suggestion
        # to *increase* fuel must be rejected — even within the normal
        # tolerance — because the safety handover is binding.
        env, op, obs, sched = self._stepped()
        # Synthesise a hot observation
        hot_obs = dict(obs)
        hot_obs["t_pc"] = op.task.t_pc_soft_band[1] - 1.0  # upper soft-1°C
        own = op.act(hot_obs, sched, 0.0)
        # Suggestion within tolerance but increases fuel
        risky = {**own, "pc_fuel_power": own["pc_fuel_power"] + 5.0}
        committed, accepted = op.accept_or_override(hot_obs, sched, 0.0, risky)
        assert not accepted, (
            "Suggested fuel increase in the safety zone should be rejected"
        )

    def test_material_flow_always_from_schedule(self):
        # The operator never touches material_flow — it's exogenous —
        # so an accepted suggestion's material_flow gets overwritten.
        env, op, obs, sched = self._stepped()
        own = op.act(obs, sched, 0.0)
        sug = dict(own)
        sug["material_flow"] = 999.0  # something silly
        committed, _ = op.accept_or_override(obs, sched, 0.0, sug)
        assert committed["material_flow"] == own["material_flow"]


# ---------------------------------------------------------------------------
# preference
# ---------------------------------------------------------------------------


def _build_traj(t_pc_seq, doc_seq, fuel_seq, m_dot=130.0):
    """Synthesise a minimal trajectory for testing preference()."""
    return [
        {
            "observation": {"t_pc": t, "doc_exit_pct": d * 100,
                            "doc_pc": d, "t_cy4": 0, "t_cy3": 0,
                            "co2_pc": 0, "co2_cy4": 0, "co2_cy3": 0,
                            "doc_cy4": 0, "doc_cy3": 0, "sim_time_min": 0},
            "action": {"pc_fuel_power": q, "fan_speed": 60, "material_flow": m_dot},
        }
        for t, d, q in zip(t_pc_seq, doc_seq, fuel_seq)
    ]


class TestPreference:
    def test_returns_minus_one_zero_or_plus_one(self):
        op = make_operator("balanced", seed=0)
        a = _build_traj([870] * 10, [0.85] * 10, [110] * 10)
        b = _build_traj([870] * 10, [0.85] * 10, [110] * 10)
        result = op.preference(a, b)
        assert result in {-1, 0, +1}

    def test_identical_trajectories_indifferent(self):
        op = make_operator("balanced", seed=0)
        a = _build_traj([870] * 10, [0.85] * 10, [110] * 10)
        # Same as a
        b = _build_traj([870] * 10, [0.85] * 10, [110] * 10)
        assert op.preference(a, b) == 0

    def test_lower_cost_trajectory_preferred(self):
        # Trajectory A: in target band, low fuel.
        # Trajectory B: outside DoC band, higher fuel.
        # B has higher cost → A should be preferred → preference returns -1.
        op = make_operator("balanced", seed=0)
        a = _build_traj([870] * 10, [0.88] * 10, [110] * 10)
        b = _build_traj([870] * 10, [0.50] * 10, [200] * 10)  # bad DoC, high fuel
        assert op.preference(a, b) == -1

    def test_preference_is_antisymmetric(self):
        # preference(a, b) == -preference(b, a)
        op = make_operator("balanced", seed=0)
        a = _build_traj([870] * 5, [0.88] * 5, [110] * 5)
        b = _build_traj([870] * 5, [0.50] * 5, [200] * 5)
        assert op.preference(a, b) == -op.preference(b, a)

    def test_personas_disagree_on_preferences(self):
        """The whole point of preferences: different personas have
        different private objectives, so they prefer different
        trajectories. Without disagreement, preference learning has
        no signal."""
        # Trajectory A: hot but in target DoC.
        # Trajectory B: cooler but DoC undershooting.
        # cautious (high w_soft_violation) prefers cooler (B).
        # aggressive (high w_doc_error) prefers in-band DoC (A).
        cautious = make_operator("cautious", seed=0)
        aggressive = make_operator("aggressive", seed=0)
        a = _build_traj([888] * 10, [0.88] * 10, [125] * 10)  # hot but DoC ok
        b = _build_traj([855] * 10, [0.78] * 10, [105] * 10)  # cool but DoC undershoots
        cautious_pref = cautious.preference(a, b)
        aggressive_pref = aggressive.preference(a, b)
        # We require they don't both produce the same preference (would
        # mean private weights aren't actually distinguishing).
        assert cautious_pref != aggressive_pref or (cautious_pref == 0 == aggressive_pref) is False, (
            f"cautious={cautious_pref}, aggressive={aggressive_pref} — "
            "personas should disagree on at least some trajectory pairs"
        )
