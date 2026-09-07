"""
Author: Nathaniel Assayag

Derives X0, the PC-Gym simulator's steady state.
Starts from the provided simulator's steady state, holds the plant at the steady
operating point until convergence.

"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import make_pcgym_env, STATE_KEYS
from cement_pc_sim import NOMINAL_OPERATING_POINT
from cement_pc_sim.process_env import default_config
from cement_pc_sim._internal.steady_state import lookup_steady_state, default_table

# provided simulator steady operating point
ACTIONS_STEADY = np.array([NOMINAL_OPERATING_POINT[k] for k in ("material_flow", "pc_fuel_power", "fan_speed")]) 
X0_PROVIDED = np.array([lookup_steady_state(default_table(), dict(NOMINAL_OPERATING_POINT), config=default_config(), refine=False)[k] for k in STATE_KEYS])

MAX_STEPS = 5000  
SETTLE_WINDOW = 100 
CONVERGE_THRESHOLD = 1e-5  

# Run the PC-Gym simulator until all states converge, i.e. max diff over 100 steps for all states < THRESHOLD
def main():
    env = make_pcgym_env(n_steps=MAX_STEPS, x0=X0_PROVIDED.copy())
    state, _ = env.reset()
    state_history = [state.copy()]

    settled = False
    for _ in range(MAX_STEPS):
        state, _, done, _, _ = env.step(ACTIONS_STEADY.copy())
        state_history.append(state.copy())
        if len(state_history) > SETTLE_WINDOW:
            window = np.array(state_history[-(SETTLE_WINDOW + 1):])
            change = window.max(axis=0) - window.min(axis=0)
            if np.all(change < CONVERGE_THRESHOLD):
                settled = True
                break
        if done:
            break

    final = state_history[-1]
    if not settled:
        print("WARNING: not settled")
        sys.exit(1)

    print("Steady state reached")
    print(f"X0 = np.array([{', '.join(f'{v:.4f}' for v in final)}])")


if __name__ == "__main__":
    main()
