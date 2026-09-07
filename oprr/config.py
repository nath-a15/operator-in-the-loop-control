"""
Author: Nathaniel Assayag

The shared configuration
"""

import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc-gym" / "src"))
sys.path.insert(0, str(ROOT / "cement_pc_sim_export"))

STATE_KEYS = ["t_pc", "t_cy4", "t_cy3", "doc_pc", "doc_cy4", "doc_cy3"]
DT_MIN = 5.0 # length of a step in minutes
DT_H = DT_MIN / 60.0 

# PC-Gym Steady State, view steady_state.py
X0 = np.array([900.5745, 797.9064, 652.4700, 0.9220, 0.05, 0.05])

# action bounds [material feed rate in t/h, fuel power in GJ/h, fan speed %]
A_LOW  = np.array([90.0, 50.0, 50.0])
A_HIGH = np.array([180.0, 140.0, 100.0])
# observation/state bounds [3 temperatures, 3 DoC fractions]
# required by PC-Gym, but unused
O_LOW  = np.array([0.0] * 6)
O_HIGH = np.array([1200.0, 1200.0, 1200.0, 1.0, 1.0, 1.0])

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# the clone deployed as the assistant in chapters 5 and 7 (best variant of table 5.1, one fixed seed)
DEPLOYED_CLONE = "clone_mem_bc_s0"


def make_pcgym_env(n_steps, x0=None):
    from pcgym import make_env

    if x0 is None:
        x0 = X0.copy() # start from the steady state, if not specified

    env_params = {
        "model": "cement_calcination",
        "N": n_steps,
        "tsim": n_steps * DT_H,
        "integration_method": "casadi",
        "normalise_a": False,
        "normalise_o": False,
        "a_space": {"low": A_LOW.copy(), "high": A_HIGH.copy()},
        "o_space": {"low": O_LOW.copy(), "high": O_HIGH.copy()},
        # We do not use pc-gym's reward interface. The setpoint below is added because a reward spec is required. 
        # The value is arbitrary and does not affect behaviour. 
        "SP": {"t_pc": [875] * (n_steps)}, # we set the value to the soft band midpoint for readability
        "x0": x0.copy(),
    }
    env = make_env(env_params)
    split_fuel_heating = env.model.split_fuel_heating
    assert split_fuel_heating is False, f"split_fuel_heating={split_fuel_heating} should be False"
    return env

# Used to convert the observations returned by PC-Gym to Operator format
def obs_to_dict(obs):
    return {
        "t_pc": float(obs[0]),
        "t_cy4": float(obs[1]),
        "t_cy3": float(obs[2]),
        "doc_pc": float(obs[3]),
        "doc_cy4": float(obs[4]),
        "doc_cy3": float(obs[5]),
        "doc_exit_pct": float(obs[3]) * 100.0, # doc_pc in percentage, 
    }

# Used to convert the actions returned by the Operator to PC-Gym format
def action_to_array(action_dict):
    return np.array([
        action_dict["material_flow"],
        action_dict["pc_fuel_power"],
        action_dict["fan_speed"],
    ])
