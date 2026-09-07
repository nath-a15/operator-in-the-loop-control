"""
Author: Nathaniel Assayag

Compute the cost terms, supports the default 4 terms as well as other rewards used in Chapter 9
Other rewards options are 2 terms and misspecified 2-term
"""

import numpy as np

from cement_pc_sim.task import ControlTask, score_step

TASK = ControlTask()

COST_TERMS = ["specific_fuel", "doc_error", "soft_violation", "hard_violation"]


def compute_cost_terms(t_pc, doc_exit_pct, pc_fuel_power, material_flow):
    # From the provided simulator, but this method allows us to use our weights down the line
    metrics = score_step(
        TASK,
        t_pc=t_pc,
        doc_exit_pct=doc_exit_pct,
        pc_fuel_power=pc_fuel_power,
        material_flow=material_flow,
    )
    soft_violation = (max(0.0, -metrics.t_pc_soft_slack_lower) + max(0.0, -metrics.t_pc_soft_slack_upper))
    cost_terms = np.array([
        metrics.specific_fuel_gj_per_t,
        abs(metrics.doc_error_pct),
        soft_violation,
        float(metrics.hard_violation), # convert bool into binary
    ])
    return cost_terms


def compute_cost_for_structure(t_pc, doc_exit_pct, pc_fuel_power, material_flow, structure="4term"):
    # Allows us to use different reward structures
    default_cost = compute_cost_terms(t_pc, doc_exit_pct, pc_fuel_power, material_flow)
    if structure == "4term":
        return default_cost
    elif structure == "2term":
        return default_cost[[0, 2]] # reuses specific fuel and soft violation
    elif structure == "misspec2":
         # reuse specific fuel only, and use the normalised squared distance from the middle of the soft band (860.0, 890.0)
        return np.array([default_cost[0], ((t_pc - 875.0) / 15.0) ** 2])
    else:
        raise ValueError(f"unknown cost structure {structure!r}")
