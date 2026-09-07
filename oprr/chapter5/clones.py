"""
Author: Nathaniel Assayag

Trains the four baseline clones: BC, DAgger, BC with memory and DAgger with memory.

Usage from /chapter5:
    python clones.py                       
    python clones.py --no-memory           
"""

import argparse
import sys 
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import make_pcgym_env, STATE_KEYS, DT_MIN, X0, OUTPUT_DIR, obs_to_dict
from core.metrics import autonomous_metrics, PERSONA_STRINGS, SCHEDULES
from chapter5.demos import DEMO_DIR

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import PERSONAS, ReferenceOperator
from cement_pc_sim.schedules import SHIPPED_SCHEDULES
from cement_pc_sim.task import ControlTask

# Learning constants
HIDDEN_SZ = 64
LEARNING_RT = 1e-3
BATCH_SZ = 128
EPOCHS = 200

MEMO = [3, 12] # view states 15min and 60 min ago
INPUTS = STATE_KEYS + ["action_material_flow"] 
USE_MEMO = True # turn off with --no-memory
N_INPUTS = len(INPUTS) + (len(MEMO) * len(INPUTS)) # n = 21


# Provided 
TASK = ControlTask()
ENVELOPE = Envelope()
FUEL_LO, FUEL_HI = ENVELOPE.pc_fuel_power
FAN_LO, FAN_HI = ENVELOPE.fan_speed


class BCPolicy(nn.Module):
    def __init__(self, n_inputs, n_actions=2, hidden=HIDDEN_SZ):
        super().__init__()
        # two hidden layers
        self.net = nn.Sequential( nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)

class Memory:
    # Stores all the past states
    # if memory is too short we simply return the oldest entry we have available. 
    # at step 5 for example we would return step 2 for 15min memory, and step 0 for 60 minutes.

    def __init__(self):
        self.memory = []

    def update(self, obs_dict, material_flow):
        self.memory.append([obs_dict[k] for k in STATE_KEYS] + [material_flow])

    def get_memory_inputs(self):
        n = len(self.memory)
        ret = []

        for dist in MEMO:
            index = max(0, n - 1 - dist)
            ret+= self.memory[index]

        return ret


def build_initial_dataset():
    # Given the generated demonstrations, we need to preprocess them to get our dataset.
    # We need to match the action k with state k-1 as demos currently have actions matched with the resulting states.
    # Also, we add the material flow to the input rows and if memory is on we enhance the input with past states.
    input_rows, output_rows = [], []
    x0_dict = obs_to_dict(X0)

    for persona in PERSONA_STRINGS:
        for sched in SCHEDULES:
            df = pd.read_parquet(DEMO_DIR / f"{persona}_{sched}.parquet")
            memory = Memory()
            prev = x0_dict
            for _, row in df.iterrows():
                material_flow = float(row["action_material_flow"])
                input_row = [prev[k] for k in STATE_KEYS] + [material_flow]
                if USE_MEMO:
                    memory.update(prev, material_flow)
                    input_row += memory.get_memory_inputs()
                input_rows.append(input_row)
                output_rows.append([row["action_pc_fuel_power"],
                               row["action_fan_speed"]])
                prev = {k: row[k] for k in STATE_KEYS}

    return (np.array(input_rows, dtype=np.float32),
            np.array(output_rows, dtype=np.float32))


# Training our clones

def fit(X, Y, epochs, seed):
    # Z-score inputs and outputs, minimise MSE, and return clone, z-score stats, and training loss
    Xt = torch.tensor(X)
    Yt = torch.tensor(Y)
    stats = {
        "inp_mean": Xt.mean(dim=0),
        "inp_std": Xt.std(dim=0).clamp(min=1e-6), # clamp to avoid / 0
        "out_mean": Yt.mean(dim=0),
        "out_std": Yt.std(dim=0).clamp(min=1e-6),
    }
    Xt_zscore = (Xt - stats["inp_mean"]) / stats["inp_std"]
    Yt_zscore = (Yt - stats["out_mean"]) / stats["out_std"]

    torch.manual_seed(seed)
    clone = BCPolicy(n_inputs=X.shape[1], hidden=HIDDEN_SZ)
    optim = torch.optim.Adam(clone.parameters(), lr=LEARNING_RT)
    mse = nn.MSELoss()

    clone.train()
    for _ in range(epochs):
        index = torch.randperm(len(Xt_zscore))
        for i in range(0, len(Xt_zscore), BATCH_SZ):
            rndm_indices = index[i:i + BATCH_SZ]
            loss = mse(clone(Xt_zscore[rndm_indices]), Yt_zscore[rndm_indices])
            optim.zero_grad()
            loss.backward()
            optim.step()
    clone.eval()

    with torch.no_grad():
        train_loss = mse(clone(Xt_zscore), Yt_zscore).item()

    return clone, stats, train_loss 

def predict(clone, stats, input_row):
    # Zscore input, predict, undo prediction zscore, and clamp the predicted action in action bounds
    x = torch.tensor(input_row, dtype=torch.float32)
    x_zscore = (x - stats["inp_mean"]) / stats["inp_std"]

    with torch.no_grad():
        prediction_zscore = clone(x_zscore.unsqueeze(0))
        prediction = prediction_zscore * stats["out_std"] + stats["out_mean"]
        prediction = prediction.squeeze(0)

    return (float(prediction[0].clamp(FUEL_LO, FUEL_HI)), float(prediction[1].clamp(FAN_LO, FAN_HI)))


def run_clone(clone, stats, schedule_name, seed, label_persona=None):
    # If label_persona is none, the clone acts alone and we return the trajectory
    # If we add a labeller, the clone still acts alone, but we query the labeller to get the expert output at every state

    schedule = SHIPPED_SCHEDULES[schedule_name]()
    n_steps = int(schedule.duration_min / DT_MIN)
    env = make_pcgym_env(n_steps=n_steps+1, x0=X0.copy()) # pc gym ends one step early
    state, _ = env.reset()

    if label_persona is not None:
        operator = ReferenceOperator(task=TASK, config=PERSONAS[label_persona],
                                envelope_for_noise=ENVELOPE, seed=seed)
    else:
        operator = None

    memory = Memory()
    input_rows, output_rows, trajectory = [], [], []
    last_clone_action = None          

    for step_i in range(n_steps):
        t_min = step_i * DT_MIN
        state_dict = obs_to_dict(state)
        material_flow = float(schedule(t_min))
        input_row = [state_dict[k] for k in STATE_KEYS] + [material_flow]
        if USE_MEMO:
            memory.update(state_dict, material_flow)
            input_row += memory.get_memory_inputs()

        if operator is not None:
            # here the clone runs the plant and the operator is only used to label
            # hence, to get the correct labels we must update the last action to the previous clone action that was
            # applied to the plant instead of the last operator label
            if last_clone_action is not None:
                # we only update when the operator's decision interval passed, otherwise he must still return the past label.
                if (t_min - operator._loop.last_decision_min >= operator.config.decision_interval_min):
                    operator._loop.pc_fuel_power = float(last_clone_action[0])
                    operator._loop.fan_speed = float(last_clone_action[1])
            label = operator.act(state_dict, schedule, t_min)
            input_rows.append(input_row)
            output_rows.append([label["pc_fuel_power"], label["fan_speed"]])

        fuel, fan = predict(clone, stats, input_row)
        last_clone_action = (fuel, fan)
        state, _, _, _, _ = env.step(np.array([material_flow, fuel, fan]))
        trajectory.append({"step": step_i, "t_pc": float(state[0]), "doc_exit_pct": float(state[3]) * 100.0,
                    "fuel": fuel, "fan": fan, "material_flow": material_flow})

    return (np.array(input_rows, dtype=np.float32), np.array(output_rows, dtype=np.float32), pd.DataFrame(trajectory))

def evaluate(clone, stats, seed=999):
    # Run the clone and return trajectory as well as soft band % and hard violation count
    _, _, trajectory = run_clone(clone, stats, "daily_cycle", seed)

    all_metrics = autonomous_metrics( trajectory["t_pc"].values, trajectory["doc_exit_pct"].values,
        trajectory["fuel"].values, trajectory["material_flow"].values)

    metrics = { "soft_band_pct": all_metrics["soft_band_pct"], "hard_violations": all_metrics["hard_violations"]}

    return metrics, trajectory


def save(clone, stats, loss, seed, memory_tag, bc_or_dagger, trajectory, label_persona=None):
    prefix = f"clone_{memory_tag}_{bc_or_dagger}_s{seed}"

    # save the model
    torch.save({
        "clone_state_dict": clone.state_dict(),
        "inp_mean": stats["inp_mean"], "inp_std": stats["inp_std"],
        "out_mean": stats["out_mean"], "out_std": stats["out_std"],
        "train_loss": loss,"n_inputs": N_INPUTS, 
        "memory_time_stamps": MEMO if USE_MEMO else [],
        "seed": seed, "bc_or_dagger": bc_or_dagger, "label_persona": label_persona,
    }, OUTPUT_DIR / f"{prefix}_model.pt")

    # save the trajectory
    trajectory.to_csv(OUTPUT_DIR / f"{prefix}_traj.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()

    global USE_MEMO, N_INPUTS
    USE_MEMO = not args.no_memory
    N_INPUTS = len(INPUTS) + (len(MEMO) * len(INPUTS)) if USE_MEMO else len(INPUTS)

    memory_tag = "mem" if USE_MEMO else "nomem"
    seed_strings = [s.strip() for s in args.seeds.split(",")]
    seeds = [int(s) for s in seed_strings if s]

    print(f"Chapter 5 clones, with {memory_tag}, seeds {seeds}")

    for seed in seeds:
        # first iter, only the experts act (BC)
        label_persona = PERSONA_STRINGS[seed % len(PERSONA_STRINGS)] # select round robin one persona as labeller per seed

        X, Y = build_initial_dataset()

        clone, stats, loss = fit(X, Y, EPOCHS, seed=seed)
        metrics, trajectory = evaluate(clone, stats)
        save(clone, stats, loss, seed, memory_tag, "bc", trajectory)

        print(f"seed {seed} bc: loss={loss:.4f}, soft-band={metrics['soft_band_pct']:.1f}%, hard={metrics['hard_violations']}")

        # next iter, we run bc and label the visited states to enhance our dataset
        for schedule_name in SCHEDULES:
            Xn, Yn, _ = run_clone(clone, stats, schedule_name, seed=seed + 1000, label_persona=label_persona)
            X = np.concatenate([X, Xn])
            Y = np.concatenate([Y, Yn])
        clone, stats, loss = fit(X, Y, EPOCHS, seed=seed)
        metrics, trajectory = evaluate(clone, stats)
        save(clone, stats, loss, seed, memory_tag, "dagger", trajectory, label_persona)

        print(
        f"seed {seed} dagger ({label_persona}): loss={loss:.4f}, "
        f"soft-band={metrics['soft_band_pct']:.1f}%, hard={metrics['hard_violations']}")


if __name__ == "__main__":
    main()
