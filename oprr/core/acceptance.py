"""
Author: Nathaniel Assayag

The operator's accept/override

We keep the safety veto verbatim from the provided operator class (cement_pc_sim/operator.py).
We replace the proximity test with our Boltzmann model.
"""

import copy

import numpy as np

from core.cost import compute_cost_terms
from core.safety import SOFT_HI
from scipy.special import expit

K_STEPS = 5 # the operator look ahead steps
BETA = 1.0 # the rationality parameter
BIAS_TERM = 2.2 # the bias term


def look_ahead_cost_terms(env, fuel, fan, upcoming_material_flow):
    # the k-step grounding function and compute cost terms on top
    # returns the mean cost terms of holding the action pair over the upcoming material flow,
    # simulated from a copy of the plant like the MPC's look_ahead_cost, kept as terms because the learner needs them
    simulator = copy.deepcopy(env)
    cost_terms = []
    for material_flow in upcoming_material_flow:
        state, _, _, _, _ = simulator.step(np.array([material_flow, fuel, fan]))
        cost_terms.append(compute_cost_terms(float(state[0]), float(state[3]) * 100.0, fuel, material_flow))
    return np.mean(cost_terms, axis=0)


class AcceptancePolicy:

    def __init__(self, operator, persona_weights, k=K_STEPS, beta=BETA, bias=BIAS_TERM, seed=0):
        self.operator = operator
        self.persona_weights = np.asarray(persona_weights, dtype=float)
        self.k = k
        self.beta = beta
        self.bias = bias
        self.random = np.random.RandomState(seed) 

    def accept_or_override(self, obs_dict, schedule, t_min, suggested, env, upcoming_material_flow):
        # Returns (own_action, committed_action, accepted, cost_terms_sug, cost_terms_own)

        # First, we get the operator's intended action
        own = self.operator.act(obs_dict, schedule, t_min) 

        sug_fuel = suggested["pc_fuel_power"]
        sug_fan = suggested["fan_speed"]

        material_flows = upcoming_material_flow[:self.k] # take the first k upcoming material flow disturbances

        # ground the own and sug actions and compute their cost terms
        cost_terms_own = look_ahead_cost_terms(env, own["pc_fuel_power"], own["fan_speed"], material_flows)
        cost_terms_sug = look_ahead_cost_terms(env, sug_fuel, sug_fan, material_flows)

        # Safety Veto, or Safety Rule, kept verbatim from the provided code
        in_safety_zone = obs_dict["t_pc"] > SOFT_HI - self.operator.config.safety_band_c
        if in_safety_zone and sug_fuel > own["pc_fuel_power"]:
            accepted = False
        else:
            # Boltzmann Model, P(accept) = σ(β·(J_own − J_sug) + b)
            J_own = np.dot(self.persona_weights, cost_terms_own)
            J_sug = np.dot(self.persona_weights, cost_terms_sug)
            p_accept = expit(self.beta * (J_own - J_sug) + self.bias)

            accepted = bool(self.random.rand() < p_accept)

        committed = dict(suggested) if accepted else dict(own)
        committed["material_flow"] = own["material_flow"]
        self.sync(committed)

        return own, committed, accepted, cost_terms_sug, cost_terms_own

    def sync(self, committed):
        # the operator's act() method depends on its last action
        # When a suggestion is accepted, we want the last action to be the suggestion not its own action
        loop = self.operator._loop
        loop.pc_fuel_power = float(committed["pc_fuel_power"])
        loop.fan_speed = float(committed["fan_speed"])
