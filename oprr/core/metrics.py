"""
Author: Nathaniel Assayag

Centralizes the metrics used in our experiments.
"""

import numpy as np

from core.cost import TASK, compute_cost_terms

from cement_pc_sim.operator import PERSONAS
from cement_pc_sim.schedules import SHIPPED_SCHEDULES

PERSONA_STRINGS = ["cautious", "balanced", "aggressive"]


def get_persona_weights(persona):
    # get the given persona's 4 private weights
    obj = PERSONAS[persona].private_objective
    return np.array([obj.w_specific_fuel, obj.w_doc_error, obj.w_soft_violation, obj.w_hard_violation])


# Trajectory metrics

def compute_trajectory_cost_terms(t_pc, doc_exit_pct, fuel, material_flow):
    # Compute the four cost terms at every timestep of a trajectory
    # Returns (n_steps, 4)
    return np.array([compute_cost_terms(a, b, c, d) for a, b, c, d in zip(t_pc, doc_exit_pct, fuel, material_flow)])


def trajectory_metrics(t_pc, doc_exit_pct, fuel, material_flow):
    # Compute the mean of the first three cost terms, the hard violations count, and the soft band %
    t_pc = np.asarray(t_pc, dtype=float)
    cost_terms = compute_trajectory_cost_terms(t_pc, doc_exit_pct, fuel, material_flow)
    soft_lo, soft_hi = TASK.t_pc_soft_band
    return {
        "specific_fuel": float(cost_terms[:, 0].mean()),
        "doc_band_err": float(cost_terms[:, 1].mean()),
        "temp_viol": float(cost_terms[:, 2].mean()),
        "hard_violations": int(cost_terms[:, 3].sum()), # this term is binary
        "soft_band_pct": float(((t_pc >= soft_lo) & (t_pc <= soft_hi)).mean() * 100), # the % of steps in band
    }


def J(cost_terms, weights):
    # Compute the mean cost of a trajectory given weights
    return float((np.asarray(cost_terms) @ np.asarray(weights)).mean())


# No Operator in the loop
def autonomous_metrics(t_pc, doc_exit_pct, fuel, material_flow):
    # Trajectory metrics with no operator in the loop
    metrics = trajectory_metrics(t_pc, doc_exit_pct, fuel, material_flow)
    cost_terms = compute_trajectory_cost_terms(t_pc, doc_exit_pct, fuel, material_flow)
    # add per persona costs
    for p in PERSONA_STRINGS:
        metrics[f"J_{p}"] = J(cost_terms, get_persona_weights(p))
    return metrics


# With an operator

def operating_weights(df, operating):
    # Allows us to obtain the "true" operator cost, or the cost under whoever was actually operating
    # operating: a persona string if only one operator, or (personas, switch_steps)
    # Ex: operating = (["balanced", "cautious"], [150])  where we start on balanced and switch to cautious at 150
    # Returns (n, 4) weights of whoever is operating

    if isinstance(operating, str): # one operator only
        return np.tile(get_persona_weights(operating), (len(df), 1))

    personas, switch_steps = operating
    steps = df["step"].values

    weights = np.tile(get_persona_weights(personas[0]),(len(df), 1))
    for i, switch_step in enumerate(np.atleast_1d(switch_steps)):
        weights[steps >= switch_step] = get_persona_weights(personas[i + 1])

    return weights


def inloop_metrics(df, operating):
    # Trajectory metrics with at least one operator in the loop
    t_pc = df["t_pc"].values
    doc = df["doc_exit_pct"].values
    fuel = df["fuel"].values
    material_flow = df["material_flow"].values

    metrics = trajectory_metrics(t_pc, doc, fuel, material_flow)
    cost_terms = compute_trajectory_cost_terms(t_pc, doc, fuel, material_flow)
    # mean trajectory cost under the current operator's weights
    metrics["J_operating"] = float((cost_terms * operating_weights(df, operating)).sum(1).mean())
    # both accepted and safety rule override are bools
    metrics["acceptance_pct"] = float(df["accepted"].mean() * 100)
    metrics["safety_rule_override"] = float(df["safety_rule_override"].mean())
    return metrics


# schedules

SCHEDULES = ["steady", "daily_cycle", "ramps"]

class RepeatedSchedule:
    # The base schedule repeated back to back. 
    # a look ahead past the last cycle reads the start of the next one
    def __init__(self, base_schedule, repeats):
        self.base_schedule = base_schedule
        self.repeats = repeats
        self.duration_min = base_schedule.duration_min * self.repeats

    def __call__(self, t_min):
        return self.base_schedule(t_min % self.base_schedule.duration_min)

    def is_ramp_starting_within(self, t_min, lookahead_min):
        return self.base_schedule.is_ramp_starting_within(
            t_min % self.base_schedule.duration_min, lookahead_min)


def get_schedule(name, repeats=1):
    # always periodic, even for one cycle, duration_min sets the episode length
    return RepeatedSchedule(SHIPPED_SCHEDULES[name](), repeats)

# Step Windows

DAILY_CYCLE_STEPS = 288
HIGH_FLOW_WINDOW = (192, 287) # in daily cycle, during this window the material flow is maximum (150 t/h)


def high_flow_window(cycle=0):
    # Allows us to get the high flow window on back to back daily cycles.
    lo, hi = HIGH_FLOW_WINDOW
    return cycle * DAILY_CYCLE_STEPS + lo, cycle * DAILY_CYCLE_STEPS + hi


def get_window(df, lo, hi):
    # Get rows with lo <= step <= hi
    return df[(df["step"] >= lo) & (df["step"] <= hi)]
