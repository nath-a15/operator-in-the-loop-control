"""
Author: Nathaniel Assayag

Given (persona, schedule) pair: the persona's operator runs
on the reference simulator starting from config.X0. Then, the
identical action sequence is replayed through PC-Gym, also starting from X0. 
In both simulators, we set k_ambient to 0.024 to model a warmed-up plant, and split_fuel_heating defaults to false.

Usage:
    python simulator_comparison.py  # defaults to: balanced / daily_cycle (Figs 3.1/3.2)
    python simulator_comparison.py --persona aggressive --schedule ramps   # aggressive / ramps (Figs 3.3/3.4)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import make_pcgym_env, DT_MIN, X0, STATE_KEYS, action_to_array

CHAPTER_DIR = Path(__file__).resolve().parent


# Runs the persona operator, on the provided schedule for n_steps.
# Returns two lists. actions[k] and state[k] are the action taken before step k and the state at step k
def run_provided_sim(persona, schedule, n_steps, seed=0):
    from cement_pc_sim.process_env import ProcessEnv, default_config
    from cement_pc_sim._internal.heat_transfer_model import AmbientLossParams
    from cement_pc_sim.operator import PERSONAS, ReferenceOperator
    from cement_pc_sim.task import ControlTask
    from cement_pc_sim.envelope import Envelope

    operator = ReferenceOperator(
        task=  ControlTask(),
        config=PERSONAS[persona],
        envelope_for_noise=Envelope(),
        seed=seed,
    )

    # constant k_ambient=0.024 set to warmup state
    config = default_config()
    config.ambient_loss = AmbientLossParams(
        k_ambient_early=0.024,
        k_ambient_late=0.024,
        k_ambient_warmup_early=0.024,
        k_ambient_warmup_late=0.024,
    )
    env = ProcessEnv(config=config)
    env.reset()  
    # start from state X0, co2 is recomputed from scratch at every step and behaviour is identical regardless of init
    env._state = {
        "t_pc": X0[0], "t_cy4": X0[1], "t_cy3": X0[2],
        "doc_pc": X0[3], "doc_cy4": X0[4], "doc_cy3": X0[5],
        "co2_pc": 0.0, "co2_cy4": 0.0, "co2_cy3": 0.0,
    }

    obs = env._observation()
    actions, states = [], []
    for step in range(n_steps):
        sim_time_min = step * DT_MIN
        action = operator.act(obs, schedule, sim_time_min)
        obs, _ = env.step(action)
        actions.append(dict(action))
        states.append({k: obs[k] for k in STATE_KEYS})
    return actions, states

# Runs the recorded actions through PC-Gym
# Returns the list of states
def replay_pcgym(actions):
    n = len(actions)
    env = make_pcgym_env(n_steps=n+1, x0=X0.copy()) # pc gym ends one step early
    state, _ = env.reset()
    
    states = []
    for step in range(n):
        action_arr = action_to_array(actions[step])
        state, _, _, _, _ = env.step(action_arr)
        states.append({
            "t_pc": state[0], "t_cy4": state[1],
            "t_cy3": state[2], "doc_pc": state[3],
            "doc_cy4": state[4], "doc_cy3": state[5],
        })
    return states


# Fig Helpers

COLOURS = ("#1f4e9c", "#c0392b", "#1e8449")   # pc, cy4, cy3

# for the report
FIG_IDS = {
    ("balanced", "daily_cycle"): ("3_1", "3_2"),
    ("aggressive", "ramps"): ("3_3", "3_4"),
}

FIGURES = (
    ("temp", "Temperature (°C)", "Temperature: Gigaton vs PC-Gym",["t_pc", "t_cy4", "t_cy3"]),
    ("doc", "Degree of calcination", "Degree of calcination: Gigaton vs PC-Gym", ["doc_pc", "doc_cy4", "doc_cy3"]))


def setup_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "figure.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.5,
    })


def plot_comparison(gigaton_states, pc_states, keys, ylabel, title, out_path):
    import matplotlib.pyplot as plt
    setup_style()
    hours = np.arange(1, len(gigaton_states) + 1) * DT_MIN / 60.0 # x-coordinates in hours

    _, ax = plt.subplots(figsize=(10, 5))
    for states, style, tag, alpha in ((gigaton_states, "-",  "Gigaton", 1.0),
                                      (pc_states,      "--", "PC-Gym", 0.85)):
        for key, colour in zip(keys, COLOURS):
            y = [s[key] for s in states]
            ax.plot(hours[:len(y)], y, style, color=colour, alpha=alpha, label=f"{key} ({tag})")

    ax.set(xlabel="Time (hours)", ylabel=ylabel, title=title, xlim=(0, hours[-1]))
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--persona", default="balanced",
                   choices=["balanced", "cautious", "aggressive"])
    p.add_argument("--schedule", default="daily_cycle",  choices=["daily_cycle", "ramps", "steady"])
    args = p.parse_args()

    from core.metrics import get_schedule
    schedule = get_schedule(args.schedule)
    n_steps = int(schedule.duration_min / DT_MIN)

    run_name = f"{args.persona}_{args.schedule}"

    print("\n Running Gigaton simulator")
    actions, gigaton_states = run_provided_sim(args.persona, schedule, n_steps)
    print("\n Running PC-Gym")
    pc_states = replay_pcgym(actions)

    state_pairs = list(zip(gigaton_states, pc_states))
    # per step error arrays
    dT = np.array([abs(gigaton["t_pc"] - pc_gym["t_pc"]) for gigaton, pc_gym in state_pairs])
    ddoc = 100.0 * np.array([abs(gigaton["doc_pc"] - pc_gym["doc_pc"]) for gigaton, pc_gym in state_pairs])

    row = {"run": run_name, "n_steps_compared": len(state_pairs),
           "mean_abs_dT_pc_C": dT.mean(), "max_abs_dT_pc_C": dT.max(), "final_abs_dT_pc_C": dT[-1],
           "mean_abs_ddoc_exit_%": ddoc.mean(), "max_abs_ddoc_exit_%": ddoc.max(), "final_abs_ddoc_exit_%": ddoc[-1]}
    pd.DataFrame([row]).to_csv(CHAPTER_DIR / f"table_3_1_deviation_{run_name}.csv", index=False)

    fig_ids = FIG_IDS.get((args.persona, args.schedule), (None, None))
    for fig_id, (kind, ylabel, title, keys) in zip(fig_ids, FIGURES):
        name = (f"fig_{fig_id}_{kind}_{run_name}.png" if fig_id
                else f"fig_{kind}_{run_name}.png")
        plot_comparison(gigaton_states, pc_states, keys, ylabel, title,
                        CHAPTER_DIR / name)


if __name__ == "__main__":
    main()
