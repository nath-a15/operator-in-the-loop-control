"""
Author: Nathaniel Assayag

Runs all our chapter 7 and 9 experiments.         

Models:
    - operator 
    - offline, offline weights + MPC + no learning
    - clone, BC + memory our best performing clone
    - oprr, MPC + learning from each accept or override
    - r-oprr, rule-based oprr our proposed solution

Usage and all commands used for our tables:
    python run_experiment.py 7.1
    python run_experiment.py 7.2
    python run_experiment.py 7.3
    python run_experiment.py 7.4

    python run_experiment.py 9.1 --lam 0
    python run_experiment.py 9.1 --lam 0.3
    python run_experiment.py 9.1 --lam 1
    python run_experiment.py 9.1 --lam 3
    python run_experiment.py 9.1 --lam 10
    python run_experiment.py 9.3
    python run_experiment.py 9.4 --lam 1
    python run_experiment.py 9.4 --lam 3

Table 9.2 is ran in autonomous.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import argparse

from config import DEPLOYED_CLONE, OUTPUT_DIR, STATE_KEYS
from core.episodes import operator_episode, in_the_loop_episode
from core.metrics import inloop_metrics, autonomous_metrics
from chapter5.clones import BCPolicy, Memory, predict, INPUTS
from chapter5.preferences import STRUC_FILENAMES 

ALL_MODELS = ("operator", "offline", "clone", "oprr", "r-oprr") 
OUR_MODELS = ("offline", "clone", "oprr", "r-oprr")
MODELS_WITH_MPC = ("offline", "oprr", "r-oprr")
ONLINE_MODELS = ("oprr", "r-oprr")

LAMBDA = 1.0 # default for all chapter 7
SEEDS = "0,1,2,3,4"

TABLE_SHORTCUTS = {
    "7.1": dict(persona="balanced", models=ALL_MODELS),
    "7.2": dict(persona="balanced", switch=(150, "cautious"), repeats=2, models=ALL_MODELS),
    "7.3": dict(persona="cautious", repeats=2, anchor_off_step=288, models=ONLINE_MODELS), 
    "7.4": dict(persona="balanced", switch=(150, "cautious"), repeats=3, auto_step=576, models=OUR_MODELS), 
    "9.1": dict(persona="balanced", switch=(150, "cautious"), repeats=2, models=MODELS_WITH_MPC), # lambda sweep, requires multiple runs
    # 9.2 experiments with different cost structures and is ran in autonomous.py
    "9.3": dict(persona="cautious", cold_start=True, models=ONLINE_MODELS),
    "9.4": dict(persona="balanced", switch=(150, "cautious"), repeats=2, schedule="ramps", models=ALL_MODELS), # ramps, ran with lambda 1 and 3
}
# when not specified
DEFAULT = dict(schedule="daily_cycle", repeats=1, switch=None, anchor_off_step=None, auto_step=None, cold_start=False)

def load_and_normalise_cost_weights():
    # note here we only use the default cost structure
    cost_weights = np.load(OUTPUT_DIR / f"{STRUC_FILENAMES['4term']}.npz")["cost_weights"]
    return cost_weights / cost_weights.sum() * 4.0 # total mass is four like our cold start

class Clone:
    # Wrapper to use our offline trained clone in the loop, used with BC + mem
    def __init__(self, model_path):
        data = torch.load(model_path, map_location="cpu", weights_only=False)
        n_inputs = data["n_inputs"]
        self.clone = BCPolicy(n_inputs=n_inputs)
        self.clone.load_state_dict(data["clone_state_dict"])
        self.clone.eval()
        self.stats = {
            "inp_mean": data["inp_mean"],
            "inp_std": data["inp_std"],
            "out_mean": data["out_mean"],
            "out_std": data["out_std"],
        }
        self.use_memory = n_inputs > len(INPUTS)
        self.memory = Memory()

    def suggest(self, obs, material_flow):
        input_row = [obs[k] for k in STATE_KEYS] + [material_flow]

        if self.use_memory:
            self.memory.update(obs, material_flow)
            input_row += self.memory.get_memory_inputs()

        return predict(self.clone, self.stats, input_row)


def run(table_name, seeds, lam, out_dir, model_override=None):
    settings = DEFAULT.copy()
    settings.update(TABLE_SHORTCUTS[table_name])
    cost_weights = load_and_normalise_cost_weights()
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_override is not None: # allows specifying models 
        models_to_run = model_override
    else:
        models_to_run = settings["models"]

    results = []
    for model in models_to_run:
        for seed in seeds:
            if model == "operator":
                df = operator_episode(settings["persona"], settings["schedule"], seed, 
                                      switch=settings["switch"], repeats=settings["repeats"])
                df = df.assign(accepted=np.nan, safety_rule_override=np.nan)
            else:
                # Episode Settings
                if model == "clone":
                    clone = Clone(OUTPUT_DIR / f"{DEPLOYED_CLONE}_model.pt")
                else: 
                    clone = None
                learn = False
                use_safety_cap = False
                use_move_penalty = False
                if model in ONLINE_MODELS:
                    learn = True
                if model == "r-oprr":
                    use_safety_cap= True
                if lam > 0:
                    use_move_penalty = True
                
                df = in_the_loop_episode(settings["persona"], seed, cost_weights, lam,
                         schedule_name=settings["schedule"], schedule_repeats=settings["repeats"], clone=clone,
                         switch=settings["switch"], learn=learn, cold_start=settings["cold_start"],
                         use_move_penalty=use_move_penalty, use_safety_cap= use_safety_cap,
                         anchor_off_step=settings["anchor_off_step"], auto_step=settings["auto_step"])

            # Save
            out_file = out_dir / f"{model}__seed{seed}.parquet"
            df.to_parquet(out_file, index=False)

            # Metrics to print
            if settings["switch"] is None:
                operating = settings["persona"]
            else:
                operating = ([settings["persona"], settings["switch"][1]],[settings["switch"][0]])

            if settings["auto_step"] is None:
                metrics = inloop_metrics(df, operating)
            else:
                auto_df = df[df["step"] >= settings["auto_step"]]
                metrics = autonomous_metrics(auto_df["t_pc"].values, auto_df["doc_exit_pct"].values, auto_df["fuel"].values, auto_df["material_flow"].values)
                
            result = {
                "model": model,
                "seed": seed,
            }
            result.update(metrics)
            results.append(result)

            metric_strings = []
            for name, value in metrics.items():
                metric_strings.append(f"{name} {value:.3f}")

            print(f"{model} seed {seed}: " + "  ".join(metric_strings))

    summary = pd.DataFrame(results)
    summary = summary.groupby("model").mean(numeric_only=True)
    summary = summary.drop(columns="seed")
    print(f"\n{table_name} mean over seeds")
    print(summary.round(3).to_string())
    print(f"saved in {out_dir}")   


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", choices=list(TABLE_SHORTCUTS))
    parser.add_argument("--seeds", default=SEEDS)
    parser.add_argument("--lam", type=float, default=LAMBDA)
    parser.add_argument("--models", default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]

    if args.models is not None:
        model_override = args.models.split(",")
    else:
        model_override = None

    if args.table in ("9.1", "9.4"):
        out_dir = OUTPUT_DIR / f"table_{args.table}_lam{args.lam}" # the lambda sweep and 9.4 tests two lambdas
    else:
        out_dir = OUTPUT_DIR / f"table_{args.table}"

    run(args.table, seeds, args.lam, out_dir, model_override)


if __name__ == "__main__":
    main()
