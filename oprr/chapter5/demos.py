"""
Author: Nathaniel Assayag

3 personas x 3 schedules = 9 demo files ran on PC GYM with the provided operators
"""
import sys 
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from config import make_pcgym_env, obs_to_dict, action_to_array, DT_MIN, X0, OUTPUT_DIR

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import PERSONAS, ReferenceOperator
from cement_pc_sim.schedules import SHIPPED_SCHEDULES
from cement_pc_sim.task import ControlTask

DEMO_DIR = OUTPUT_DIR / "demos"

# Given a persona and a schedule generate a demo
def generate_demo(persona_name, schedule_name):
    
    schedule = SHIPPED_SCHEDULES[schedule_name]()
    n_steps = int(schedule.duration_min / DT_MIN)

    env = make_pcgym_env(n_steps=n_steps + 1, x0=X0.copy()) # pc gym ends one step early
    state, _ = env.reset()

    operator = ReferenceOperator(
        task= ControlTask(),
        config= PERSONAS[persona_name],
        envelope_for_noise= Envelope(),
        seed=0,
    )

    rows = []
    for i in range(n_steps):
        # Get the operator's actions
        obs_dict = obs_to_dict(state)
        action_dict = operator.act(obs_dict, schedule, i * DT_MIN)
        action_arr = action_to_array(action_dict)

        next_state, _ , _, _ , _ = env.step(action_arr)

        # Note that we save the action with its next state not the current state to facilitate cost evaluations down the line
        row = {
            "t_pc": float(next_state[0]),
            "t_cy4": float(next_state[1]),
            "t_cy3": float(next_state[2]),
            "doc_pc": float(next_state[3]),
            "doc_cy4": float(next_state[4]),
            "doc_cy3": float(next_state[5]),
            "doc_exit_pct": float(next_state[3]) * 100.0,
            "action_material_flow": action_dict["material_flow"],
            "action_pc_fuel_power": action_dict["pc_fuel_power"],
            "action_fan_speed": action_dict["fan_speed"],
        }
        rows.append(row)
        state = next_state

    return pd.DataFrame(rows)


def main():
    DEMO_DIR.mkdir(exist_ok=True, parents=True)

    personas = list(PERSONAS.keys())
    schedules = list(SHIPPED_SCHEDULES.keys())

    for persona in personas:
        for sched_name in schedules:
            out_path = DEMO_DIR / f"{persona}_{sched_name}.parquet"
            demo = generate_demo(persona, sched_name)
            demo.to_parquet(out_path, index=False)

    print(f"\nAll demos saved to {DEMO_DIR}")

if __name__ == "__main__":
    main()
