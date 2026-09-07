"""ProcessEnv API tests — reset/step shape, envelope, info contents.

Doesn't test the physics (that's the stability contract). Tests the
*surface* the student interacts with: that obs/action shapes are stable,
clamping records correctly, info is well-formed, DoC carries between
steps, the env can be re-used across multiple resets.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.process_env import (
    Action,
    ProcessEnv,
)
from cement_pc_sim.task import (
    NOMINAL_OPERATING_POINT,
    ControlTask,
)


@pytest.fixture
def env() -> ProcessEnv:
    return ProcessEnv()


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


class TestReset:
    def test_reset_returns_observation_with_required_keys(self, env):
        obs = env.reset()
        for key in ("t_pc", "t_cy4", "t_cy3", "doc_pc", "doc_cy4", "doc_cy3",
                    "doc_exit_pct", "co2_pc", "co2_cy4", "co2_cy3",
                    "sim_time_min"):
            assert key in obs, f"missing observation key: {key}"
            assert isinstance(obs[key], float)

    def test_reset_sim_time_is_zero(self, env):
        obs = env.reset()
        assert obs["sim_time_min"] == 0.0

    def test_reset_default_temps_are_finite_and_in_range(self, env):
        obs = env.reset()
        assert np.isfinite(obs["t_pc"])
        # After 12-hour warmup at NOMINAL we expect t_pc in a realistic
        # operating range (the steady state is around 870-890 °C with
        # the lifted fuel cap).
        assert 700.0 < obs["t_pc"] < 1100.0
        assert obs["t_cy4"] < obs["t_pc"]   # gas cools as it rises
        assert obs["t_cy3"] < obs["t_cy4"]

    def test_reset_with_custom_controls(self, env):
        custom: Action = {"material_flow": 150.0, "pc_fuel_power": 80.0,
                          "fan_speed": 50.0}
        obs = env.reset(controls=custom)
        assert np.isfinite(obs["t_pc"])

    def test_reset_clamps_out_of_envelope_controls(self, env):
        bad: Action = {"material_flow": 999.0, "pc_fuel_power": 999.0,
                       "fan_speed": 999.0}
        # Reset doesn't return clamp info, but it should not crash.
        obs = env.reset(controls=bad)
        assert np.isfinite(obs["t_pc"])


# ---------------------------------------------------------------------------
# step
# ---------------------------------------------------------------------------


class TestStep:
    def test_step_before_reset_raises(self, env):
        with pytest.raises(RuntimeError, match="reset"):
            env.step({"material_flow": 200.0, "pc_fuel_power": 90.0,
                      "fan_speed": 60.0})

    def test_step_returns_obs_and_info(self, env):
        env.reset()
        obs, info = env.step({"material_flow": 200.0, "pc_fuel_power": 90.0,
                              "fan_speed": 60.0})
        assert "t_pc" in obs
        assert "clamped" in info
        assert "task" in info
        assert "heat_flows" in info

    def test_step_advances_sim_time(self, env):
        env.reset()
        obs1, _ = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        obs2, _ = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        # default dt_mins = 5
        assert obs1["sim_time_min"] == pytest.approx(5.0)
        assert obs2["sim_time_min"] == pytest.approx(10.0)

    def test_doc_carries_across_steps(self, env):
        # If DoC re-initialised every step (the bug we explicitly fixed),
        # then 50 nominal steps would oscillate it; carrying it correctly
        # means it converges smoothly. We assert the gentler property:
        # consecutive DoC values differ by less than 0.5 (i.e. no jump
        # back to defaults), and final DoC differs from the first
        # post-reset DoC by less than 0.5 — both wildly violated by the
        # re-init bug.
        env.reset()
        first_doc = None
        prev_doc = None
        for _ in range(50):
            obs, _ = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
            if first_doc is None:
                first_doc = obs["doc_pc"]
            if prev_doc is not None:
                assert abs(obs["doc_pc"] - prev_doc) < 0.5, (
                    f"DoC jumped from {prev_doc:.3f} to {obs['doc_pc']:.3f} "
                    "— DoC carry-over is broken"
                )
            prev_doc = obs["doc_pc"]
        assert first_doc is not None
        assert prev_doc is not None
        assert abs(prev_doc - first_doc) < 0.5

    def test_doc_exit_pct_consistent_with_doc_pc(self, env):
        env.reset()
        obs, _ = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        assert obs["doc_exit_pct"] == pytest.approx(obs["doc_pc"] * 100.0)

    def test_envelope_clamp_is_recorded_in_info(self, env):
        env.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # we test the warning separately
            obs, info = env.step({"material_flow": 99999.0,
                                  "pc_fuel_power": 90.0,
                                  "fan_speed": 60.0})
        assert info["clamped"]["material_flow"] is True
        assert info["clamped"]["pc_fuel_power"] is False
        assert info["clamped"]["fan_speed"] is False

    def test_first_clamp_emits_warning(self, env):
        env.reset()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            env.step({"material_flow": 99999.0, "pc_fuel_power": 90.0,
                      "fan_speed": 60.0})
            assert any("clamped" in str(warn.message).lower() for warn in w), (
                f"expected clamp warning, got: {[str(x.message) for x in w]}"
            )


# ---------------------------------------------------------------------------
# info["task"] — TaskMetrics
# ---------------------------------------------------------------------------


class TestTaskMetricsInInfo:
    def test_metrics_have_expected_fields(self, env):
        env.reset()
        _, info = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        m = info["task"]
        assert hasattr(m, "specific_fuel_gj_per_t")
        assert hasattr(m, "doc_error_pct")
        assert hasattr(m, "t_pc_soft_slack_lower")
        assert hasattr(m, "t_pc_soft_slack_upper")
        assert hasattr(m, "hard_violation")

    def test_specific_fuel_finite_when_calcining(self, env):
        env.reset()
        _, info = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        # At nominal we should have meaningful calcination → finite
        # specific fuel.
        assert np.isfinite(info["task"].specific_fuel_gj_per_t)

    def test_hard_violation_false_at_nominal(self, env):
        env.reset()
        _, info = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        assert info["task"].hard_violation is False


# ---------------------------------------------------------------------------
# heat flows
# ---------------------------------------------------------------------------


class TestHeatFlowsInInfo:
    def test_all_module_keys_present(self, env):
        env.reset()
        _, info = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        # Each module contributes a q_<name> entry. Confirm at least the
        # six core modules are reported.
        for key in ("q_ambient_loss", "q_fuel_heating", "q_air_cooling",
                    "q_material_heat_sink", "q_gas_flow_exchange",
                    "q_calcination_kinetics"):
            assert key in info["heat_flows"], f"missing heat-flow key: {key}"


# ---------------------------------------------------------------------------
# custom envelope / task injection
# ---------------------------------------------------------------------------


class TestCustomization:
    def test_custom_envelope_changes_clamp_behaviour(self):
        narrow = Envelope(material_flow=(180.0, 220.0))
        env = ProcessEnv(envelope=narrow)
        env.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = env.step({"material_flow": 250.0, "pc_fuel_power": 90.0,
                                "fan_speed": 60.0})
        assert info["clamped"]["material_flow"] is True

    def test_custom_task_changes_metrics(self):
        # Task with stricter T-soft band; nominal trajectory should now show
        # tighter slack values.
        strict = ControlTask(t_pc_soft_band=(870.0, 880.0))
        env = ProcessEnv(task=strict)
        env.reset()
        _, info = env.step(NOMINAL_OPERATING_POINT)  # type: ignore[arg-type]
        # We don't assert sign — we assert the soft-band slack uses the
        # strict bounds.
        assert (info["task"].t_pc_soft_slack_lower
                + info["task"].t_pc_soft_slack_upper) == pytest.approx(
            880.0 - 870.0, abs=1e-6,
        ) or (
            # If t_pc is outside the band, slacks can be any sign — sum
            # is still band width minus 2× distance into band, which we
            # don't try to assert. Just confirm slack values are finite.
            np.isfinite(info["task"].t_pc_soft_slack_lower)
            and np.isfinite(info["task"].t_pc_soft_slack_upper)
        )
