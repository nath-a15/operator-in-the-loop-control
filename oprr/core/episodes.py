"""
Author: Nathaniel Assayag

Running the plant, different configurations:
    - operator_episode, one or more operators, no suggestions
    - auto_episode, no operator in the loop, MPC auto 
    - in_the_loop_episode, operator in the loop
"""

import numpy as np
import pandas as pd

from config import DT_MIN, X0, make_pcgym_env, obs_to_dict
from core.acceptance import AcceptancePolicy, K_STEPS as OPERATOR_K_STEPS
from core.cost import COST_TERMS
from core.learner import OPRR
from core.metrics import get_persona_weights, get_schedule
from core.mpc import MPCController
from core.safety import SOFT_HI

from cement_pc_sim.envelope import Envelope
from cement_pc_sim.operator import PERSONAS, make_operator

# Helpers

def init_episode(schedule_name, repeats=1, look_ahead_steps=0):
    schedule = get_schedule(schedule_name, repeats)
    n_steps = int(schedule.duration_min / DT_MIN)
    # Add look_ahead_steps to allow simulation after the final steps
    # Add +1 because pc gym stops one step early 
    env = make_pcgym_env(n_steps=n_steps + look_ahead_steps + 1, x0=X0.copy()) 
    state, _ = env.reset()
    return schedule, n_steps, env, state


def create_row(step, state, material_flow, fuel, fan):
    row = {"step": step}
    row.update(obs_to_dict(state))
    row["material_flow"] = material_flow
    row["fuel"] = fuel
    row["fan"] = fan
    return row

def get_upcoming_material_flows(schedule, t_min, look_ahead_steps):
    upcoming_material_flow = []
    for i in range(look_ahead_steps):
        time = t_min + i * DT_MIN
        upcoming_material_flow.append(schedule(time))
    return upcoming_material_flow

# Episodes

def operator_episode(persona, schedule_name="daily_cycle", seed=0, switch=None, repeats=1):
    #  one or more operators running the plant, switch=(step, persona) indicates when the operator changes
    schedule, n_steps, env, state = init_episode(schedule_name, repeats)
    operator = make_operator(persona, envelope_for_noise=Envelope(), seed=seed)

    rows = []
    for step in range(n_steps):
        if switch is not None and step == switch[0]:
            operator.config = PERSONAS[switch[1]]
        action = operator.act(obs_to_dict(state), schedule, step * DT_MIN)
        fuel, fan, material_flow = action["pc_fuel_power"], action["fan_speed"], action["material_flow"]
        state, _, _, _, _ = env.step(np.array([material_flow, fuel, fan]))
        # Note we append the action with the next state as in demos.py
        rows.append(create_row(step, state, material_flow, fuel, fan))

    return pd.DataFrame(rows)


def auto_episode(cost_weights, schedule_name="daily_cycle", structure="4term"):
    # no operator in the loop, MPC auto 
    # this method supports different structures, useful for ablation studies
    # Note that the cost weights must match the structure

    mpc = MPCController(cost_weights, structure=structure)
    schedule, n_steps, env, _ = init_episode(schedule_name, look_ahead_steps=mpc.look_ahead_steps)

    rows = []
    for step in range(n_steps):
        material_flows = get_upcoming_material_flows(schedule, step * DT_MIN, mpc.look_ahead_steps)
        fuel, fan = mpc.suggest(env, material_flows)
        state, _, _, _, _ = env.step(np.array([material_flows[0], fuel, fan]))
        # Note we append the action with the next state as in demos.py
        rows.append(create_row(step, state, material_flows[0], fuel, fan))
    return pd.DataFrame(rows)

def in_the_loop_episode(persona, seed, cost_weights, lam, schedule_name="daily_cycle", schedule_repeats=1, clone=None,
                        switch=None, learn= False, cold_start= False, use_move_penalty=False, use_safety_cap=False,
                        anchor_off_step=None, auto_step=None):
    # Operator in the loop run

    # cost_weights are the offline learned weights used as our initial weights
    # lam is the move penalty factor
    # clone is used to pass a clone in the loop instead of an MPC controller
    # switch=(step, persona) indicates when the operator changes
    # learn determines if we update the weights online
    # cold_start determines if we use the offline cost weights or start from all weights = 1 (used only in ablation)

    is_clone = clone is not None
    oprr = None
    if is_clone:
        look_ahead_steps = OPERATOR_K_STEPS
    else: 
        # If not a clone we need to set up the mpc and learner
        mpc = MPCController(cost_weights=cost_weights, use_move_penalty=use_move_penalty,lam=lam,
                                use_safety_cap=use_safety_cap)
        look_ahead_steps = max(mpc.look_ahead_steps, OPERATOR_K_STEPS) # the mpc and the operator both simulate forward
        if learn:
            if cold_start: # we cannot cold start offline weights
                cost_weights = np.ones(len(cost_weights))
            # When safety cap is used we exclude the safety rule overrides
            exclude_safety_rule_overrides=use_safety_cap
            oprr = OPRR(cost_weights, exclude_safety_rule_overrides=exclude_safety_rule_overrides)
            mpc.cost_weights = oprr.cost_weights

    schedule, n_steps, env, state = init_episode(schedule_name, schedule_repeats, look_ahead_steps)
    operator = make_operator(persona, envelope_for_noise=Envelope(), seed=seed)
    acceptance = AcceptancePolicy(operator, get_persona_weights(persona), seed=seed)

    rows = []
    for step in range(n_steps):
        t_min = step * DT_MIN
        obs_dict = obs_to_dict(state)

        if switch is not None and step == switch[0]:
            operator.config = PERSONAS[switch[1]] # note that we do not reset integrals, last_decision_min, RNG
            acceptance.persona_weights = get_persona_weights(switch[1])
        
        material_flows = get_upcoming_material_flows(schedule, t_min, look_ahead_steps)
        safety_band = operator.config.safety_band_c

        # Get the suggested action
        if is_clone:
            sug_fuel, sug_fan = clone.suggest(obs_dict, material_flows[0])
        else:
            if anchor_off_step is not None and step == anchor_off_step:
                mpc.use_move_penalty = False
            if use_safety_cap:
                sug_fuel, sug_fan = mpc.suggest(env, material_flows[:mpc.look_ahead_steps],obs_dict["t_pc"], safety_band)
            else: 
                sug_fuel, sug_fan = mpc.suggest(env, material_flows[:mpc.look_ahead_steps])

        # Accept or Override the suggested action
        if auto_step is not None and step >= auto_step:
            # switch to autonomous
            committed = {"pc_fuel_power": sug_fuel, "fan_speed": sug_fan, "material_flow": material_flows[0]}
            own = {"pc_fuel_power": np.nan, "fan_speed": np.nan}
            accepted = False
            safety_rule_override = False
        else: 
            own, committed, accepted, cost_terms_sug, cost_terms_own = acceptance.accept_or_override(
            obs_dict, schedule, t_min, {"pc_fuel_power": sug_fuel, "fan_speed": sug_fan}, env, material_flows)
            # Determine whether the override was a safety rule override
            safety_rule_override = obs_dict["t_pc"] > SOFT_HI - safety_band and sug_fuel > own["pc_fuel_power"]
            if oprr is not None:
                mpc.cost_weights = oprr.update(cost_terms_sug, cost_terms_own, accepted, safety_rule_override=safety_rule_override)

        if is_clone: 
           weights = np.full(len(COST_TERMS), np.nan)
        else:
            mpc.set_anchor(committed["pc_fuel_power"], committed["fan_speed"])
            weights = mpc.cost_weights

        state, _, _, _, _ = env.step(np.array([committed["material_flow"], committed["pc_fuel_power"],
                                                        committed["fan_speed"]]))

        row = create_row(step, state, committed["material_flow"], committed["pc_fuel_power"], committed["fan_speed"])
        row["sug_fuel"] = sug_fuel
        row["sug_fan"] = sug_fan
        row["own_fuel"] = own["pc_fuel_power"]
        row["own_fan"] = own["fan_speed"]
        row["accepted"] = accepted
        row["safety_rule_override"] = safety_rule_override

        for name, weight in zip(COST_TERMS, weights):
            row[f"w_{name}"] = weight

        rows.append(row)

    return pd.DataFrame(rows)
