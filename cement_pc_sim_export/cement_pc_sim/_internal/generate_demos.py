"""Generate demonstration trajectories from the reference operator.

Replays :class:`operator.ReferenceOperator` against each shipped schedule
under :class:`process_env.ProcessEnv` and serialises the full per-step
trajectory to parquet. Output goes under ``demonstrations/``.

The generated files are committed to the repo. ``test_operator.py``
re-runs this module with the same seed and checks bitwise equality —
if a physics or operator change breaks the demos, CI catches it and the
author has to regenerate deliberately.

Run as:

    python -m cement_pc_sim._internal.generate_demos
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import (
    PERSONAS,
    ReferenceOperator,
)
from cement_pc_sim.process_env import ProcessEnv
from cement_pc_sim.schedules import (
    SHIPPED_SCHEDULES,
    Schedule,
)
from cement_pc_sim.task import ControlTask, Objective


def _find_demos_dir() -> Path:
    """Locate the demonstrations directory, agnostic to whether this file
    lives at the package root (in-repo dev layout) or under ``_internal/``
    (shipped layout where demonstrations sit one level up)."""
    here = Path(__file__).parent
    if (here / "demonstrations").exists():
        return here / "demonstrations"
    if (here.parent / "demonstrations").exists():
        return here.parent / "demonstrations"
    raise FileNotFoundError(
        f"demonstrations directory not found near {here}"
    )


DEMOS_DIR = _find_demos_dir()


def run_one(schedule: Schedule, persona: str, *, seed: int = 0) -> pd.DataFrame:
    """Replay one persona against ``schedule``. Returns a DataFrame.

    Each row records the observation, the action, the per-step task
    metrics, the default-weight objective decomposition (so an
    inverse-RL learner can see ``J_i`` directly), and per-module heat
    flows.
    """
    envelope = Envelope()
    task = ControlTask()
    objective = Objective()
    env = ProcessEnv(envelope=envelope, task=task)
    operator = ReferenceOperator(task=task, config=PERSONAS[persona],
                                 envelope_for_noise=envelope, seed=seed)

    obs = env.reset()
    n_steps = int(schedule.duration_min / env.config.dt_mins)
    rows: list[dict] = []
    for i in range(n_steps):
        sim_time_min = float(i * env.config.dt_mins)
        action = operator.act(obs, schedule, sim_time_min)
        obs, info = env.step(action)
        m = info["task"]
        decomposition = objective.decompose(m)
        row = {
            "persona": persona,
            "t_sim_min": obs["sim_time_min"],
            "t_pc": obs["t_pc"],
            "t_cy4": obs["t_cy4"],
            "t_cy3": obs["t_cy3"],
            "doc_pc": obs["doc_pc"],
            "doc_cy4": obs["doc_cy4"],
            "doc_cy3": obs["doc_cy3"],
            "doc_exit_pct": obs["doc_exit_pct"],
            "co2_pc": obs["co2_pc"],
            "co2_cy4": obs["co2_cy4"],
            "co2_cy3": obs["co2_cy3"],
            "action_material_flow": action["material_flow"],
            "action_pc_fuel_power": action["pc_fuel_power"],
            "action_fan_speed": action["fan_speed"],
            "specific_fuel_gj_per_t": m.specific_fuel_gj_per_t,
            "doc_error_pct": m.doc_error_pct,
            "t_pc_soft_slack_lower": m.t_pc_soft_slack_lower,
            "t_pc_soft_slack_upper": m.t_pc_soft_slack_upper,
            "hard_violation": m.hard_violation,
            "objective_total":         objective.cost(m),
            "obj_w_specific_fuel":     decomposition["specific_fuel"],
            "obj_w_doc_error":         decomposition["doc_error"],
            "obj_w_soft_violation":    decomposition["soft_violation"],
            "obj_w_hard_violation":    decomposition["hard_violation"],
            "envelope_clamped_material_flow": info["clamped"].get("material_flow", False),
            "envelope_clamped_pc_fuel_power": info["clamped"].get("pc_fuel_power", False),
            "envelope_clamped_fan_speed": info["clamped"].get("fan_speed", False),
        }
        for k, v in info["heat_flows"].items():
            row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Generate the 3 personas × 3 schedules grid of demonstrations."""
    DEMOS_DIR.mkdir(exist_ok=True)
    for persona in PERSONAS:
        for sched_name, schedule_factory in SHIPPED_SCHEDULES.items():
            schedule = schedule_factory()
            out_path = DEMOS_DIR / f"{persona}__{sched_name}.parquet"
            print(f"Generating {out_path.name} "
                  f"(persona={persona}, duration {schedule.duration_min/60:.1f}h)...")
            df = run_one(schedule, persona, seed=0)
            df.to_parquet(out_path, index=False)
            print(f"  wrote {len(df)} rows, "
                  f"t_pc range [{df['t_pc'].min():.1f}, {df['t_pc'].max():.1f}], "
                  f"doc_exit final {df['doc_exit_pct'].iloc[-1]:.1f}%, "
                  f"mean cost {df['objective_total'].mean():.2f}")


if __name__ == "__main__":
    main()
