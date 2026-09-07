"""
Author: Nathaniel Assayag

Our MPC Controller used for our experiments.

The controller supports three modes:
    - anchor off for autonomous runs with no operator
    - anchor on to penalise deviation from the last committed action
    - anchor on + safety cap to constrain suggestions, used by our proposed solution

"""

import numpy as np
import copy
from itertools import product

from config import A_HIGH, A_LOW
from core.cost import compute_cost_for_structure
from core.safety import safety_cap
from cement_pc_sim.task import NOMINAL_OPERATING_POINT

# MPC parameters
K_STEPS = 10
N_FUEL_ACTIONS = 9
N_FAN_ACTIONS = 5

# Additional actions added to our action set when the anchor is on
ANCHOR_FUEL_OFFSETS = (-8.0, -4.0, 0.0, 4.0, 8.0)
ANCHOR_FAN_OFFSETS = (-5.0, -2.5, 0.0, 2.5, 5.0)

# Action ranges
FUEL_RANGE = (float(A_LOW[1]), float(A_HIGH[1]))
FAN_RANGE = (float(A_LOW[2]), float(A_HIGH[2]))

INITIAL_FUEL = NOMINAL_OPERATING_POINT["pc_fuel_power"] # same for all personas

class MPCController:
    def __init__(self, cost_weights, look_ahead_steps=K_STEPS, n_fuel=N_FUEL_ACTIONS, n_fan=N_FAN_ACTIONS, structure="4term",
                 use_move_penalty=False, lam=1.0, use_safety_cap=False):

        # controller settings
        self.cost_weights = np.asarray(cost_weights, dtype=float)
        self.look_ahead_steps = look_ahead_steps
        self.structure = structure

        # action set
        fuel_values = np.linspace(FUEL_RANGE[0], FUEL_RANGE[1], n_fuel)
        fan_values = np.linspace(FAN_RANGE[0], FAN_RANGE[1], n_fan)
        # for default n_fuel and n_fan: 
        # Fuel: 50, 61.25, 72.5, 83.75, 95, 106.25, 117.5, 128.75, 140
        # Fan:  50, 62.5, 75, 87.5, 100
        self.action_set = list(product(fuel_values, fan_values)) # 45 action pairs in default config

        # move penalty settings
        self.use_move_penalty = use_move_penalty
        self.lam = float(lam) # move penalty strength
        self.anchor = None # starts at None

        # safety cap settings
        self.use_safety_cap = use_safety_cap

    def set_anchor(self, fuel, fan):
        # sets the last committed action as the anchor for the move penalty
        self.anchor = (fuel, fan)

    def get_action_set(self, anchored):
        # when the move penalty is on, we add action pairs near the anchor
        action_set = self.action_set.copy()
        if anchored:
            anchor_fuel, anchor_fan = self.anchor
            for fuel_offset in ANCHOR_FUEL_OFFSETS:
                for fan_offset in ANCHOR_FAN_OFFSETS:
                    fuel_value = np.clip(anchor_fuel + fuel_offset,FUEL_RANGE[0], FUEL_RANGE[1])
                    fan_value = np.clip(anchor_fan + fan_offset, FAN_RANGE[0], FAN_RANGE[1])
                    action_set.append((fuel_value, fan_value))
        return list(dict.fromkeys(action_set))

    def constrain_action_set_with_safety_cap(self, action_set, last_committed_fuel, t_pc, persona_safety_band):
        # uses the safety cap to constrain our suggestions when the cap is active
        # the action set contains the minimum fuel value, hence the constrained set is never empty
        cap = safety_cap(t_pc, last_committed_fuel, persona_safety_band)
        if cap is None:
            return action_set
        return [action for action in action_set if action[0] <= cap]

    def look_ahead_cost(self, env, fuel, fan, upcoming_material_flow):
        # Given, an action pair and material flow schedule, return the mean cost of holding the action for k steps
        simulator = copy.deepcopy(env)
        k = min(self.look_ahead_steps, len(upcoming_material_flow))
        total_cost = 0.0
        for i in range(k):
            material_flow = upcoming_material_flow[i]
            state, _, _, _, _ = simulator.step(np.array([material_flow, fuel, fan]))
            cost_terms = compute_cost_for_structure(float(state[0]), float(state[3]) * 100.0,
                                                     fuel, material_flow, structure=self.structure)
            step_cost = float(np.dot(self.cost_weights, cost_terms))
            total_cost += step_cost
        return total_cost / k

    def move_penalty(self, fuel, fan):
        # penalise moving away from the anchor, distances are normalised
        anchor_fuel, anchor_fan = self.anchor
        distance = (abs(fuel - anchor_fuel) / (FUEL_RANGE[1] - FUEL_RANGE[0])
                    + abs(fan - anchor_fan) / (FAN_RANGE[1] - FAN_RANGE[0]))
        return self.lam * distance

    def suggest(self, env, upcoming_material_flow, t_pc=None, persona_safety_band=None):
        # upcoming_material_flow allows the controller to simulate the plant forward
        # Note the upcoming material flow is also known by the operators
        # t_pc and persona_safety_band are only needed with use_safety_cap
        # Returns the suggested action pair as (fuel, fan)

        anchored = self.use_move_penalty and self.anchor is not None # useful when move penalty is on but it is the first suggestion
        action_set = self.get_action_set(anchored)
        if self.use_safety_cap:
            last_committed_fuel = self.anchor[0] if self.anchor is not None else INITIAL_FUEL
            action_set = self.constrain_action_set_with_safety_cap(action_set, last_committed_fuel, t_pc, persona_safety_band)

        best_action_score, best_fuel, best_fan = float("inf"), None, None
        for fuel, fan in action_set:
            cost = self.look_ahead_cost(env, fuel, fan, upcoming_material_flow)
            action_score = cost
            if anchored: 
                action_score += self.move_penalty(fuel, fan)

            # new best action pair
            if action_score < best_action_score:
                best_action_score, best_fuel, best_fan = action_score, fuel, fan

        return best_fuel, best_fan
