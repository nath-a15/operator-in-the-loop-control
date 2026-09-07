"""Shareable precalciner process simulator.

Public surface for the academic share package. Intended for export via the
upcoming ``export/`` script — when the package is shipped to the student
this becomes ``cement_pc_sim``.
"""

from cement_pc_sim.envelope import (
    Envelope,
    clamp_action,
)
from cement_pc_sim.gym_env import (
    OBSERVATION_KEYS,
    GymEnv,
    array_to_action,
    observation_to_array,
)
from cement_pc_sim.operator import (
    PERSONAS,
    OperatorConfig,
    ReferenceOperator,
    make_operator,
)
from cement_pc_sim.process_env import (
    Action,
    Observation,
    ProcessEnv,
    default_config,
)
from cement_pc_sim.schedules import (
    SHIPPED_SCHEDULES,
    Schedule,
    schedule_daily_cycle,
    schedule_ramps,
    schedule_steady,
)
from cement_pc_sim.task import (
    NOMINAL_OPERATING_POINT,
    ControlTask,
    Objective,
    TaskMetrics,
    score_step,
)

__all__ = [
    "Action",
    "ControlTask",
    "Envelope",
    "GymEnv",
    "NOMINAL_OPERATING_POINT",
    "OBSERVATION_KEYS",
    "Objective",
    "Observation",
    "OperatorConfig",
    "PERSONAS",
    "ProcessEnv",
    "ReferenceOperator",
    "SHIPPED_SCHEDULES",
    "Schedule",
    "TaskMetrics",
    "array_to_action",
    "clamp_action",
    "default_config",
    "make_operator",
    "observation_to_array",
    "schedule_daily_cycle",
    "schedule_ramps",
    "schedule_steady",
    "score_step",
]
