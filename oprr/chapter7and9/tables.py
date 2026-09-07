"""
Author: Nathaniel Assayag

Builds the chapter 7 and 9 tables 
Requires running run_experiment.py and autonomous.py 
First we save to a csv then create a latex from that csv file. 
Note that some metrics are in the csv only and we report the values in the text to save space

Usage from /chapter7and9:
    python tables.py      
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import OUTPUT_DIR
from core.metrics import autonomous_metrics, inloop_metrics, get_window, high_flow_window
from chapter5.tables import TABLE_DIR, LATEX_METRICS, DECIMALS, COL_NAMES
from chapter5.preferences import STRUC_FILENAMES
from run_experiment import TABLE_SHORTCUTS, DEFAULT

MODEL_NAMES = {"operator": "Operator", "offline": "Offline", "clone": "Clone", "oprr": "OPRR", "r-oprr": "R-OPRR"}
STRUCTURE_NAMES = {"4term": "4-term", "2term": "2-term", "misspec2": "Misspecified"}

# Update chapter 5 dicts with new cols and metrics
DECIMALS.update({ "acceptance_pct": 1, "safety_rule_override": 3, "J_operating": 2,
            "acc_hf": 1, "acc_hf1": 1, "acc_hf2": 1, "anchored_acceptance_pct": 1, "post_acceptance_pct": 1, "post_J_operating": 2,
            "post_soft_band_pct": 1,"J_early": 2, "train_accuracy": 0, "lam": 1})
COL_NAMES.update({"acceptance_pct": "Acc", "safety_rule_override": "Safety", "J_operating": "$J$",
            "acc_hf": "Acc HF", "acc_hf1": "Acc HF1", "acc_hf2": "Acc HF2", "acc_hf12": "Acc HF1 / HF2",
            "anchored_acceptance_pct": "Acc anchored", "post_acceptance_pct": "Acc post", "post_J_operating": "$J$ post",
            "post_soft_band_pct": r"Soft \% post", "J_early": "$J$ early", "train_accuracy": r"Fit acc \%", "lam": r"$\lambda$"})

INLOOP_LATEX_METRICS = [ 
    "acceptance_pct", "safety_rule_override", "J_operating", "specific_fuel", "doc_band_err", "soft_band_pct"]

ANCHORED_WINDOW = (0, 287)
POST_ANCHOR_WINDOW = (288, 575)
EARLY_WINDOW = (0, 149)


# get the runs

def get_table_settings(table_name):
    settings = DEFAULT.copy()
    settings.update(TABLE_SHORTCUTS[table_name])
    return settings


def get_operating_persona(settings):
    if settings["switch"] is None:
        return settings["persona"]
    else:
        personas = [settings["persona"], settings["switch"][1]]
        switch_steps = [settings["switch"][0]]
        return personas, switch_steps

def load_runs_by_model(folder):
    # Given one folder, load all runs inside and group them by model
    runs_by_model = {}

    for file_path in sorted(folder.glob("*__seed*.parquet")):
        name = file_path.stem # removes extension
        model, seed_string = name.split("__seed")
        seed = int(seed_string)

        run_by_model_by_seed_df = pd.read_parquet(file_path)

        if model not in runs_by_model:
            runs_by_model[model] = []

        runs_by_model[model].append((seed, run_by_model_by_seed_df))

    return runs_by_model


def get_window_acceptance_rate(run_df, lo, hi):
    # run df is a single run, by one model and one seed
    # accepted is a bool and we return acceptance in %
    return float(get_window(run_df, lo, hi)["accepted"].mean() * 100) 

# Table helpers

def mean_std_given_seeds(metrics_by_model_by_seed):
    # Given the metrics per model per seed, computes the mean and std and returns a list of one dict per model
    results_per_seed_df = pd.DataFrame(metrics_by_model_by_seed)
    results_by_model = []

    for model, model_results in results_per_seed_df.groupby("model", sort=False):
        result_by_model = {
            "model": model,
            "n_seeds": len(model_results),
        }

        for column in model_results.columns:
            if column == "model" or column == "seed":
                continue

            result_by_model[f"{column}_mean"] = model_results[column].mean()
            result_by_model[f"{column}_std"] = model_results[column].std()

        results_by_model.append(result_by_model)

    return results_by_model


def format_cell(row, metric_name):
    # given a row and a column metric name return the cell
    n_decimals = DECIMALS[metric_name]
    # Three types: -, mean(sd), value
    ret = "—" # if NaN for unapplicable cells
    # mean(std)
    if f"{metric_name}_mean" in row:
        mean, std = row[f"{metric_name}_mean"], row[f"{metric_name}_std"]
        if not pd.isna(mean):
            ret = f"${mean:.{n_decimals}f}_{{({std:.{n_decimals}f})}}$"
    # value
    elif not pd.isna(row[metric_name]):
        ret = f"{row[metric_name]:.{n_decimals}f}"

    return ret


def save_latex(df, path, row_label, column_metrics, merged_columns=None):
    merged_columns = merged_columns or {} # for tables where two metric values are in the same column
    table_rows = [r"\begin{tabular}{l" + "r" * len(column_metrics) + "}", r"\toprule",
                  row_label.capitalize() + " & " + " & ".join(COL_NAMES[m] for m in column_metrics) + r" \\", r"\midrule"]

    for _, row in df.iterrows():
        cells = []
        for metric in column_metrics:
            if metric in merged_columns:
                metric_a, metric_b = merged_columns[metric]
                cells.append(f"{format_cell(row, metric_a)} / {format_cell(row, metric_b)}")
            else:
                cells.append(format_cell(row, metric))
        table_rows.append(f"{row[row_label]} & " + " & ".join(cells) + r" \\")
    table_rows += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(table_rows), encoding="utf-8")


def save_csv_then_latex(name, table, row_label, column_metrics, merged_columns=None):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLE_DIR / f"table_{name}.csv"
    pd.DataFrame(table).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    tex_path = TABLE_DIR / f"table_{name}.tex"
    save_latex(df, tex_path, row_label, column_metrics, merged_columns)
    print(f"saved {csv_path}\nsaved {tex_path}")


# tables

def get_inloop_metrics_by_model_by_seed(table_name, get_additional_metrics=None):
    # one row per model per seed
    # get_additional_metrics computes extra metrics when needed
    settings = get_table_settings(table_name)
    operating_persona = get_operating_persona(settings)
    rows = []
    for model, runs in load_runs_by_model(OUTPUT_DIR / f"table_{table_name}").items():
        for seed, run in runs:
            row = {"model": MODEL_NAMES[model], "seed": seed}
            row.update(inloop_metrics(run, operating_persona))
            if get_additional_metrics is not None:
                row.update(get_additional_metrics(run))
            rows.append(row)
    return rows

def table_7_1():
    lo, hi = high_flow_window(cycle=0)
    get_additional_metrics = lambda run: {
    "acc_hf": get_window_acceptance_rate(run, lo, hi)
    }

    metrics_by_model_by_seed = get_inloop_metrics_by_model_by_seed("7.1", get_additional_metrics=get_additional_metrics)
    save_csv_then_latex("7_1_stationary", mean_std_given_seeds(metrics_by_model_by_seed),
                        "model", INLOOP_LATEX_METRICS + ["acc_hf"])

def table_7_2():
    lo1, hi1 = high_flow_window(0)
    lo2, hi2 = high_flow_window(1)
    get_additional_metrics = lambda run: {
        "acc_hf1": get_window_acceptance_rate(run, lo1, hi1),
        "acc_hf2": get_window_acceptance_rate(run, lo2, hi2)
    }

    metrics_by_model_by_seed = get_inloop_metrics_by_model_by_seed("7.2", get_additional_metrics=get_additional_metrics)
    save_csv_then_latex("7_2_drift", mean_std_given_seeds(metrics_by_model_by_seed), "model", 
                        INLOOP_LATEX_METRICS + ["acc_hf12"], merged_columns={"acc_hf12": ("acc_hf1", "acc_hf2")})

def table_7_3():
    # For this table we split into two windows anchor on and anchor off to better compare performances
    settings = get_table_settings("7.3")
    operating_persona = get_operating_persona(settings)

    anchored_lo, anchored_hi = ANCHORED_WINDOW
    post_lo, post_hi = POST_ANCHOR_WINDOW
    
    metrics_by_model_by_seed = []
    for model, runs in load_runs_by_model(OUTPUT_DIR / "table_7.3").items():
        for seed, run in runs:
            anchored_run = get_window(run, anchored_lo, anchored_hi)
            post_run = get_window(run, post_lo, post_hi)

            anchored_metrics = inloop_metrics(anchored_run, operating_persona)
            post_metrics = inloop_metrics(post_run, operating_persona)

            row = {"model": MODEL_NAMES[model],"seed": seed}

            for metric, value in anchored_metrics.items():
                row[f"anchored_{metric}"] = value

            for metric, value in post_metrics.items():
                row[f"post_{metric}"] = value

            metrics_by_model_by_seed.append(row)

    save_csv_then_latex("7_3_anchor_off", mean_std_given_seeds(metrics_by_model_by_seed),
                         "model", ["anchored_acceptance_pct","post_acceptance_pct","post_J_operating","post_soft_band_pct"])

def table_7_4():
    # For this table we only look at the metrics post the autonomous switch
    settings = get_table_settings("7.4")
    auto_step = settings["auto_step"]

    metrics_by_model_by_seed = []
    for model, runs in load_runs_by_model(OUTPUT_DIR / "table_7.4").items():
        for seed, run in runs:
            auto_run = run[run["step"] >= auto_step]
            row = {"model": MODEL_NAMES[model], "seed": seed}
            row.update(autonomous_metrics(auto_run["t_pc"].values, auto_run["doc_exit_pct"].values,
                                          auto_run["fuel"].values, auto_run["material_flow"].values))
            metrics_by_model_by_seed.append(row)
    save_csv_then_latex("7_4_auto_switch", mean_std_given_seeds(metrics_by_model_by_seed), "model", LATEX_METRICS)

def table_9_1():
    # For this table we compare the impact of different lambda values
    settings = get_table_settings("9.1")
    operating_persona = get_operating_persona(settings)

    lambda_folders = sorted(OUTPUT_DIR.glob("table_9.1_lam*"), key=lambda folder: float(folder.name.split("lam")[1]))

    metrics_by_model_by_lambda_by_seed = []
    for folder in lambda_folders:
        lam = float(folder.name.split("lam")[1])
        for model, runs in load_runs_by_model(folder).items():
            for seed, run in runs:
                row = {"model": MODEL_NAMES[model], "lam": lam, "seed": seed}
                row.update(inloop_metrics(run, operating_persona))
                metrics_by_model_by_lambda_by_seed.append(row)

    # one row per model per lambda
    metrics_df = pd.DataFrame(metrics_by_model_by_lambda_by_seed)
    metric_columns = [column for column in metrics_df.columns if column not in ("model", "lam", "seed")]

    results_by_model_by_lambda = []
    for model in settings["models"]:
        model_name = MODEL_NAMES[model]
        for lam in sorted(metrics_df["lam"].unique()):

            model_lambda_result = metrics_df[(metrics_df["model"] == model_name) & (metrics_df["lam"] == lam)]
            result = {"model": model_name, "lam": lam, "n_seeds": len(model_lambda_result)}

            # mean and std on all metrics 
            for metric in metric_columns:
                result[f"{metric}_mean"] = model_lambda_result[metric].mean()
                result[f"{metric}_std"] = model_lambda_result[metric].std()
            results_by_model_by_lambda.append(result)

    table_9_1_metrics = INLOOP_LATEX_METRICS[:3]
    save_csv_then_latex("9_1_anchor_strength", results_by_model_by_lambda, "model", ["lam"] + table_9_1_metrics)

def table_9_2():
    # auto MPC with different structures
    rows = []
    for structure, struc_name in STRUCTURE_NAMES.items():
        if structure == "4term":
            traj_file = "auto_mpc_traj.csv"
        else:
            traj_file = f"auto_mpc_{structure}_traj.csv"

        run = pd.read_csv(OUTPUT_DIR / traj_file)
        fit_data = np.load(OUTPUT_DIR / f"{STRUC_FILENAMES[structure]}.npz")
        row = {"structure": struc_name, "train_accuracy": float(fit_data["train_accuracy"]) * 100}
        row.update(autonomous_metrics(run["t_pc"].values, run["doc_exit_pct"].values,
                                      run["fuel"].values, run["material_flow"].values))
        rows.append(row)
    save_csv_then_latex("9_2_reward_structures", rows, "structure", ["train_accuracy"] + LATEX_METRICS)

def table_9_3():
    # Tests a cold start for our online models instead of starting from the offline weights
    settings = get_table_settings("9.3")
    operating_persona = get_operating_persona(settings)

    high_flow_lo, high_flow_hi = high_flow_window(cycle=0)
    early_lo, early_hi = EARLY_WINDOW

    get_additional_metrics = lambda run: {
        "acc_hf": get_window_acceptance_rate(run, high_flow_lo, high_flow_hi),
        # from the early window, we only want J_operating
        "J_early": inloop_metrics(get_window(run, early_lo, early_hi), operating_persona)["J_operating"] 
    }

    rows = get_inloop_metrics_by_model_by_seed("9.3", get_additional_metrics=get_additional_metrics)
    save_csv_then_latex("9_3_cold_start", mean_std_given_seeds(rows), "model", INLOOP_LATEX_METRICS + ["acc_hf", "J_early"])

def table_9_4():
    # Tests the ramps schedule instead of the standard daily_cycle, at different lambdas
    settings = get_table_settings("9.4")
    operating_persona = get_operating_persona(settings)

    lambda_folders = sorted( OUTPUT_DIR.glob("table_9.4_lam*"), key=lambda folder: float(folder.name.split("lam")[1]))

    metrics_by_model_by_lambda_by_seed = []

    for folder in lambda_folders:
        lam = float(folder.name.split("lam")[1])
        for model, runs in load_runs_by_model(folder).items():
            if model == "operator" and folder != lambda_folders[0]: # operator doesn't depend on lambda
                continue
            for seed, run in runs:
                row = {"model": MODEL_NAMES[model],"lam": lam,"seed": seed}
                row.update(inloop_metrics(run, operating_persona))
                metrics_by_model_by_lambda_by_seed.append(row)

    metrics_df = pd.DataFrame(metrics_by_model_by_lambda_by_seed)
    metric_columns = [column for column in metrics_df.columns if column not in ("model", "lam", "seed")]

    results_by_model_by_lambda = []
    for model in settings["models"]:
        model_name = MODEL_NAMES[model]
        if model == "operator": # don't need to iterate over lambda for operator 
            model_results = metrics_df[metrics_df["model"] == model_name]
            result = {"model": model_name,"lam": np.nan,"n_seeds": len(model_results)} # np.nan will show - in the latex table

            for metric in metric_columns:
                result[f"{metric}_mean"] = model_results[metric].mean()
                result[f"{metric}_std"] = model_results[metric].std()

            results_by_model_by_lambda.append(result)
        else:
            for lam in sorted(metrics_df["lam"].unique()):
                model_lambda_results = metrics_df[(metrics_df["model"] == model_name) & (metrics_df["lam"] == lam)]

                result = {"model": model_name,"lam": lam,"n_seeds": len(model_lambda_results)}

                for metric in metric_columns:
                    result[f"{metric}_mean"] = model_lambda_results[metric].mean()
                    result[f"{metric}_std"] = model_lambda_results[metric].std()

                results_by_model_by_lambda.append(result)

    save_csv_then_latex("9_4_ramps", results_by_model_by_lambda, "model",  ["lam"] + INLOOP_LATEX_METRICS)

TABLES = {"7.1": table_7_1, "7.2": table_7_2, "7.3": table_7_3, "7.4": table_7_4,
          "9.1": table_9_1, "9.2": table_9_2, "9.3": table_9_3, "9.4": table_9_4}

def main():
    for table_function in TABLES.values():
        table_function()

if __name__ == "__main__":
    main()
