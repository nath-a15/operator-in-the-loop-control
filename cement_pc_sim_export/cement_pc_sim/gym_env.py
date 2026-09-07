"""Gymnasium-compatible wrapper around :class:`ProcessEnv`.

Use this when you want the cement simulator to plug into the same
training loops you'd use with PC-Gym, Stable-Baselines-3, RLlib, or
cleanrl. ``ProcessEnv`` itself uses dicts for actions and observations
because they're easier to serialise; ``GymEnv`` translates to and from
the flat numpy arrays that the wider RL ecosystem expects.

The default reward is ``-Objective(default_weights).cost(metrics)`` —
a *candidate* reward, not ground truth. See the caveat in
``task.Objective``: real operators may not be optimising J at all. If
you're doing preference-based RL, ignore the reward returned here and
score trajectories with your own learned reward model instead.

This module is optional: it imports ``gymnasium`` lazily, so the rest
of the package works without that dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.process_env import (
    Observation,
    ProcessEnv,
)
from cement_pc_sim.task import (
    ControlTask,
    Objective,
)

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYMNASIUM = True
except ImportError:
    _HAS_GYMNASIUM = False
    gym = None  # type: ignore
    spaces = None  # type: ignore


# Order is fixed — the student should not depend on dict ordering.
OBSERVATION_KEYS: tuple[str, ...] = (
    "t_pc", "t_cy4", "t_cy3",
    "doc_pc", "doc_cy4", "doc_cy3",
    "doc_exit_pct",
    "co2_pc", "co2_cy4", "co2_cy3",
)


def observation_to_array(obs: Observation) -> np.ndarray:
    """Pack the observation dict into a flat float32 numpy array.

    Uses the canonical :data:`OBSERVATION_KEYS` order. Useful even
    without gymnasium — for any caller that wants array-shaped obs.
    """
    return np.array([float(obs[k]) for k in OBSERVATION_KEYS], dtype=np.float32)


def array_to_action(action: np.ndarray) -> dict[str, float]:
    """Unpack a 3-element action array into the ``Action`` dict shape."""
    return {
        "material_flow": float(action[0]),
        "pc_fuel_power": float(action[1]),
        "fan_speed": float(action[2]),
    }


if _HAS_GYMNASIUM:

    class GymEnv(gym.Env):
        """Gymnasium ``Env`` wrapping :class:`ProcessEnv`.

        Action space (3-dim, float32):
          ``[material_flow, pc_fuel_power, fan_speed]`` clipped to the
          envelope.

        Observation space (10-dim, float32):
          ``OBSERVATION_KEYS`` in canonical order.

        Reward: ``-Objective(default_weights).cost(metrics)`` per step. To
        use a different objective, pass ``objective=YourObjective(...)``.
        For preference-based RL, ignore this reward entirely.

        Termination: ``True`` when ``TaskMetrics.hard_violation`` fires
        (T_pc outside hard refractory limits).
        Truncation: after ``episode_steps`` (default 288 = 24 sim-h at
        ``dt=5min``).
        """

        metadata = {"render_modes": []}

        def __init__(self,
                     env: ProcessEnv | None = None,
                     objective: Objective | None = None,
                     episode_steps: int = 288,
                     terminate_on_hard_violation: bool = True) -> None:
            super().__init__()
            self._env = env if env is not None else ProcessEnv()
            self._objective = objective if objective is not None else Objective()
            self.episode_steps = episode_steps
            self.terminate_on_hard_violation = terminate_on_hard_violation

            envelope = self._env.envelope
            self.action_space = spaces.Box(
                low=np.array([envelope.material_flow[0],
                              envelope.pc_fuel_power[0],
                              envelope.fan_speed[0]], dtype=np.float32),
                high=np.array([envelope.material_flow[1],
                               envelope.pc_fuel_power[1],
                               envelope.fan_speed[1]], dtype=np.float32),
                dtype=np.float32,
            )

            self.observation_space = spaces.Box(
                low=np.array(
                    [200.0, 200.0, 200.0,    # temps (°C, well below typical)
                     0.0, 0.0, 0.0,           # DoCs (0–1)
                     0.0,                      # doc_exit_pct
                     0.0, 0.0, 0.0],           # CO2 (0–1)
                    dtype=np.float32),
                high=np.array(
                    [1200.0, 1200.0, 1200.0,
                     1.0, 1.0, 1.0,
                     100.0,
                     1.0, 1.0, 1.0],
                    dtype=np.float32),
                dtype=np.float32,
            )

            self._step_count = 0

        def reset(self, *, seed: int | None = None,
                  options: dict[str, Any] | None = None
                  ) -> tuple[np.ndarray, dict]:
            super().reset(seed=seed)
            controls = options.get("controls") if options else None
            obs = self._env.reset(controls=controls, seed=seed)
            self._step_count = 0
            return observation_to_array(obs), {}

        def step(self, action: np.ndarray
                 ) -> tuple[np.ndarray, float, bool, bool, dict]:
            obs_dict, info = self._env.step(array_to_action(action))
            self._step_count += 1
            reward = float(self._objective.score(info["task"]))  # negative cost
            terminated = bool(
                self.terminate_on_hard_violation and info["task"].hard_violation
            )
            truncated = self._step_count >= self.episode_steps
            return observation_to_array(obs_dict), reward, terminated, truncated, info

        def render(self) -> None:
            return None

        def close(self) -> None:
            return None

else:

    class GymEnv:  # type: ignore[no-redef]
        """Placeholder raised when gymnasium isn't installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "cement_pc_sim.GymEnv requires gymnasium. Install with: "
                "pip install gymnasium"
            )
