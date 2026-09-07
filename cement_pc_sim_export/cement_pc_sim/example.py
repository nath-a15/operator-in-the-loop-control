"""End-to-end usage example for the share package.

Runs the reference operator against the steady schedule for 4 sim-hours
and plots the resulting trajectory. Intended as the student's "Hello
world" — open this file first, run it, see the plots, then read the
README to understand what's happening.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cement_pc_sim import (
    ProcessEnv,
)
from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import ReferenceOperator
from cement_pc_sim.schedules import schedule_steady


def main() -> None:
    env = ProcessEnv()
    op = ReferenceOperator(envelope_for_noise=Envelope(), seed=0)
    schedule = schedule_steady(flow=180.0, duration_min=4 * 60.0)

    obs = env.reset()
    n_steps = int(schedule.duration_min / env.config.dt_mins)
    history: dict[str, list[float]] = {
        "t_min": [], "t_pc": [], "doc_exit_pct": [],
        "pc_fuel": [], "fan_speed": [], "material_flow": [],
    }
    for i in range(n_steps):
        t = float(i * env.config.dt_mins)
        action = op.act(obs, schedule, t)
        obs, info = env.step(action)
        history["t_min"].append(obs["sim_time_min"])
        history["t_pc"].append(obs["t_pc"])
        history["doc_exit_pct"].append(obs["doc_exit_pct"])
        history["pc_fuel"].append(action["pc_fuel_power"])
        history["fan_speed"].append(action["fan_speed"])
        history["material_flow"].append(action["material_flow"])

    h = {k: np.array(v) for k, v in history.items()}
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    ax = axes[0]
    ax.plot(h["t_min"] / 60.0, h["t_pc"], label="t_pc", color="C3")
    soft_lo, soft_hi = env.task.t_pc_soft_band
    ax.axhspan(soft_lo, soft_hi, color="C2", alpha=0.1, label="soft band")
    hard_lo, hard_hi = env.task.t_pc_hard_limits
    ax.axhline(hard_lo, color="C0", ls=":", lw=0.5)
    ax.axhline(hard_hi, color="C0", ls=":", lw=0.5)
    ax.set_ylabel("t_pc (°C)")
    ax.legend(loc="lower right")

    ax = axes[1]
    ax.plot(h["t_min"] / 60.0, h["doc_exit_pct"], label="doc_exit", color="C0")
    band_lo, band_hi = env.task.doc_exit_target_band
    ax.axhspan(band_lo, band_hi, color="C2", alpha=0.1, label="target band")
    ax.set_ylabel("doc_exit_pct (%)")
    ax.legend(loc="lower right")

    ax = axes[2]
    ax.plot(h["t_min"] / 60.0, h["pc_fuel"], label="pc_fuel_power (GJ/h)", color="C1")
    ax.plot(h["t_min"] / 60.0, h["fan_speed"], label="fan_speed (%)", color="C4")
    ax.plot(h["t_min"] / 60.0, h["material_flow"], label="material_flow (t/h)", color="C5")
    ax.set_xlabel("sim time (h)")
    ax.set_ylabel("controls")
    ax.legend(loc="lower right")

    fig.suptitle("Reference operator vs steady schedule (4 sim-hours)")
    fig.tight_layout()

    out_path = Path(__file__).parent / "example_trajectory.png"
    fig.savefig(out_path, dpi=120)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
