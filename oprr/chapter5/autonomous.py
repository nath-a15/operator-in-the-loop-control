"""
Author: Nathaniel Assayag

Runs 5.3 and 9.2 experiments, no operator in the loop

Usage from /chapter5:
    python autonomous.py  # 5.3
    python autonomous.py --structure 2term    # 9.2
    python autonomous.py --structure misspec2  # 9.2

    9.2 also uses the mpc run from the first command
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import argparse

from config import OUTPUT_DIR
from core.episodes import auto_episode, operator_episode
from core.metrics import PERSONA_STRINGS
from chapter5.preferences import STRUC_FILENAMES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", choices=list(STRUC_FILENAMES), default="4term")
    args = parser.parse_args()

    if args.structure == "4term": # we only use the operator runs for 5.3
        for persona in PERSONA_STRINGS:
            df = operator_episode(persona) # daily_cycle default
            out_file = OUTPUT_DIR / f"auto_{persona}_traj.csv"
            df.to_csv(out_file, index=False)
            print(f"saved {out_file.name}")

    cost_weights = np.load(OUTPUT_DIR / f"{STRUC_FILENAMES[args.structure]}.npz")["cost_weights"]
    df = auto_episode(cost_weights, structure=args.structure)
    if args.structure == "4term":
        out_file = OUTPUT_DIR / "auto_mpc_traj.csv"
    else:
        out_file = OUTPUT_DIR / f"auto_mpc_{args.structure}_traj.csv"

    df.to_csv(out_file, index=False)
    print(f"saved {out_file.name}")


if __name__ == "__main__":
    main()
