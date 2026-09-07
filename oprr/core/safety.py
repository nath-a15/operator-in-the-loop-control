"""
Author: Nathaniel Assayag

The declared safety cap that we assume is provided by the operators.
It is the same as the safety cap inside act() in cement_pc_sim/operator.py.

"""
from core.cost import TASK
from config import A_LOW

SOFT_HI = TASK.t_pc_soft_band[1]  # 890 C
FUEL_LO = A_LOW[1]

def safety_cap(t_pc, last_committed_fuel, persona_safety_band):
    upper_safety_threshold = SOFT_HI - persona_safety_band
    if t_pc > upper_safety_threshold:
        squeeze_frac = min(
            1.0,
            (t_pc - upper_safety_threshold) / max(persona_safety_band, 1e-9)
            )
        ceiling = last_committed_fuel * (1.0 - 0.4 * squeeze_frac)
        return max(ceiling, FUEL_LO) 
    else :
        return None
