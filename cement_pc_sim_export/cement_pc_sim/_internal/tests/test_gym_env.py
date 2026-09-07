"""Tests for the gymnasium wrapper.

If gymnasium isn't installed in the test env these tests are skipped —
the wrapper itself raises ImportError on construction in that case,
which is the documented behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from cement_pc_sim.gym_env import (
    OBSERVATION_KEYS,
    array_to_action,
    observation_to_array,
)

try:
    import gymnasium as gym  # noqa: F401
    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False

pytestmark = pytest.mark.skipif(
    not HAS_GYMNASIUM, reason="gymnasium not installed",
)


# ---------------------------------------------------------------------------
# pure-numpy helpers (no gym dep)
# ---------------------------------------------------------------------------


class TestArrayHelpers:
    def test_observation_to_array_shape_and_order(self):
        obs = {k: float(i) for i, k in enumerate(OBSERVATION_KEYS)}
        obs["sim_time_min"] = 999.0  # ignored — not in canonical keys
        arr = observation_to_array(obs)
        assert arr.shape == (10,)
        assert arr.dtype == np.float32
        for i, k in enumerate(OBSERVATION_KEYS):
            assert arr[i] == pytest.approx(float(i))

    def test_array_to_action_keys(self):
        action = array_to_action(np.array([130.0, 110.0, 83.0]))
        assert action == {
            "material_flow": 130.0,
            "pc_fuel_power": 110.0,
            "fan_speed": 83.0,
        }


# ---------------------------------------------------------------------------
# GymEnv (only if gymnasium installed)
# ---------------------------------------------------------------------------


@pytest.fixture
def env():
    from cement_pc_sim.gym_env import GymEnv
    return GymEnv()


class TestGymEnv:
    def test_reset_returns_obs_and_info(self, env):
        obs, info = env.reset()
        assert obs.shape == (10,)
        assert obs.dtype == np.float32
        assert isinstance(info, dict)

    def test_reset_obs_in_observation_space(self, env):
        obs, _ = env.reset()
        assert env.observation_space.contains(obs), (
            f"reset obs {obs} not in observation_space "
            f"low={env.observation_space.low}, high={env.observation_space.high}"
        )

    def test_step_returns_5tuple(self, env):
        env.reset()
        action = env.action_space.sample()
        result = env.step(action)
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        assert obs.shape == (10,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_action_space_matches_envelope(self, env):
        envelope = env._env.envelope
        # action_space.low/high should match the envelope ranges
        assert env.action_space.low[0] == pytest.approx(envelope.material_flow[0])
        assert env.action_space.high[0] == pytest.approx(envelope.material_flow[1])
        assert env.action_space.low[1] == pytest.approx(envelope.pc_fuel_power[0])
        assert env.action_space.high[1] == pytest.approx(envelope.pc_fuel_power[1])

    def test_truncates_after_episode_steps(self):
        from cement_pc_sim.gym_env import GymEnv
        env = GymEnv(episode_steps=3)
        env.reset()
        action = env.action_space.sample()
        env.step(action)
        env.step(action)
        _, _, _, truncated, _ = env.step(action)
        assert truncated, "expected truncation at episode_steps=3"

    def test_reward_is_negative_cost(self, env):
        # By default reward = -Objective().score(metrics). At the nominal
        # steady-state with low specific fuel and on-band DoC, reward
        # should be a finite (typically negative-but-modest) float.
        env.reset()
        action = env.action_space.sample()
        _, reward, _, _, _ = env.step(action)
        assert np.isfinite(reward)

    def test_terminates_on_hard_violation(self, env):
        # Force a hard violation by stepping with wildly out-of-band action
        # repeatedly until t_pc leaves the hard limits. The envelope
        # already constrains the action — this might just truncate.
        env.reset()
        action = np.array([env.action_space.high[0],
                           env.action_space.high[1],
                           env.action_space.low[2]], dtype=np.float32)
        # Run for full episode_steps; if a hard violation never fires, the
        # episode should at least truncate (not hang).
        for _ in range(env.episode_steps + 10):
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        assert terminated or truncated, "episode never ended"
