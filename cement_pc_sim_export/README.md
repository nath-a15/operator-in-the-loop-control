# Cement Precalciner Simulator

A precalciner physics simulator with a named control task and a reference
operator, built as a starting point for imitation- and preference-learning
research on industrial process control.

## What this is (and isn't)

Cement clinker production runs hot, slow, and constrained — a cement-plant
operator picks fuel rates and fan speeds to keep a calcination reaction
inside a target band while minimising energy. This package exposes the
physics, a target task, and a competent-but-imperfect reference operator,
so a learning agent has something to imitate, something to push beyond,
and a world to evaluate in.

It is **not**: a high-fidelity plant model, a learner, a reward function, or
a preference dataset. Those are your research design.

## Quick start

```python
from cement_pc_sim import ProcessEnv, ReferenceOperator, schedule_steady, Envelope

env = ProcessEnv()
op  = ReferenceOperator(envelope_for_noise=Envelope(), seed=0)
sch = schedule_steady(flow=180.0, duration_min=4 * 60.0)

obs = env.reset()                    # at the steady state of the nominal point
for i in range(48):                  # 48 steps × dt=5 min = 4 sim-hours
    t = i * env.config.dt_mins
    action = op.act(obs, sch, t)
    obs, info = env.step(action)
    print(obs["t_pc"], obs["doc_exit_pct"], info["task"].specific_fuel_gj_per_t)
```

Run `python example.py` for the same loop with plots.

## Physics overview (1 page)

The simulator models the **precalciner tower** — the upstream half of a
cement kiln where raw meal (mostly CaCO₃) is preheated by counter-flowing
hot gas and partially calcined to CaO before entering the rotary kiln.

Three stages, top to bottom: **CY3** (top cyclone) → **CY4** → **PC**
(precalciner combustor). Cold meal enters CY3, descends through the stages
gathering heat. Hot gas does the opposite — it comes out of the kiln and
the PC fuel combustion, rises through PC → CY4 → CY3, transferring heat
upward.

Per-stage state: temperature `t_*` (°C), degree of calcination `doc_*` ∈
[0, 1], CO₂ mole fraction `co2_*`. Six heat-flow modules compose to give
`dT/dt` at each stage:

* **AmbientLoss** — conduction/radiation to environment.
* **FuelHeating** — combustion in PC + kiln (PC fuel goes to PC stage; kiln
  fuel reaches PC via the gas-flow exchange).
* **AirCooling** — convective cooling from fan-driven air.
* **MaterialHeatSink** — sensible heat absorbed by descending meal.
* **GasFlowExchange** — upward gas flow heats stage-above, cools
  stage-below.
* **CalcinationKinetics** — Arrhenius reaction rate with CO₂ equilibrium
  suppression (Baker 1962). Heat sink from the endothermic
  `CaCO₃ → CaO + CO₂` reaction.

DoC is integrated analytically per stage; temperatures use explicit Euler
at `dt = 5 min`. The model has been verified stable across the operating
envelope at this `dt` — see *Stability contract*.

## The control task

Defined in `task.ControlTask`. Defaults are calibrated to MOK plant
steady-state operation (the simulator's parameters were refit against
plant data via `refit_steady_state.py`). The reference operator at the
nominal point lands at **t_pc ≈ 873 °C, doc_exit ≈ 87 %** — matching
plant median operation:

* **Objective**: minimise specific PC fuel (GJ per tonne of meal calcined).
* **Hard constraints**: `t_pc ∈ [840, 905] °C` — refractory damage above,
  undercalcination below.
* **Soft band**: `t_pc ∈ [860, 890] °C`, `doc_exit ∈ [85, 92] %`.
* **Disturbance**: `material_flow` is exogenous (set by an upstream
  schedule). MOK plant operates at ~120–150 t/h.

You're meant to swap any of these. The class is a `pydantic.BaseModel`
— pass your own to `ProcessEnv(task=...)`.

The objective is *decomposed* — `task.Objective` exposes per-component
weights `(w_specific_fuel, w_doc_error, w_soft_violation, w_hard_violation)`
so an inverse-RL learner can fit weights from operator demonstrations.
Each demonstration parquet records `obj_w_*` columns with each
sub-objective's contribution per step.

## The reference operator + personas

`operator.ReferenceOperator` — three layers, deliberately transparent:

1. **PI skeleton with anti-windup.** Outer loop: `pc_fuel_power` tracks
   `doc_exit_pct` against the target band. Inner loop: `fan_speed`
   holds `t_pc` in the soft band. With a *safety handover* — fuel
   ceiling squeezes downward when `t_pc` enters the upper 10 °C of the
   soft band, *before* the DoC loop demands more. Anti-windup keeps
   integrals from drifting when actions clip against the envelope.
2. **Human-shaped overlays.** Decision latency (15 sim-min between
   action updates), deadbands, rate limits, small additive noise.
3. **Sparse skilled interventions.** When the schedule shows a feed
   ramp coming within 5 sim-min, the operator bumps fuel by a
   feedforward term. Rare, recognisable events that distinguish
   intent-aware learners from naive behaviour cloners.

We ship **three personas** in `operator.PERSONAS` — same control
structure, different tunings, embodying different trade-offs:

| Persona | Trade-off | Tuning |
|---|---|---|
| `cautious` | safety > yield | low gains, wide deadbands, longer decision interval, smaller feedforward bumps |
| `balanced` | reference | middle of the road |
| `aggressive` | yield > safety margin | high gains, tight deadbands, tighter T setpoint, larger feedforward bumps |

The point of multiple personas is **preference disagreement**: in the
same observation each persona takes a different action, so an
inverse-RL learner has signal to fit `w` against. Without disagreement
the learning problem is trivial.

Each persona is a competent baseline — none of them is ground truth.
Improving on them is fair game (and the point).

## The demonstration dataset

Nine pre-generated parquet files under `demonstrations/` — one per
`(persona, schedule)` combination:

| Schedule | Duration | Description |
|---|---|---|
| `steady` | 24 h | constant 130 t/h (plant median) |
| `daily_cycle` | 24 h | three 8-h blocks at 110/130/150 t/h |
| `ramps` | 12 h | staircase 105↔160 t/h with 30-min ramps |

Files are named `<persona>__<schedule>.parquet`, e.g.
`balanced__daily_cycle.parquet`, `aggressive__ramps.parquet`.

Schema (per row):

* `persona` — string label.
* Time: `t_sim_min`.
* Observation: `t_pc`, `t_cy4`, `t_cy3`, `doc_pc`, `doc_cy4`, `doc_cy3`,
  `doc_exit_pct`, `co2_pc`, `co2_cy4`, `co2_cy3`.
* Action: `action_material_flow`, `action_pc_fuel_power`,
  `action_fan_speed`.
* Task metrics: `specific_fuel_gj_per_t`, `doc_error_pct`,
  `t_pc_soft_slack_lower`, `t_pc_soft_slack_upper`, `hard_violation`.
* **Objective decomposition** (default weights):
  `objective_total`, `obj_w_specific_fuel`, `obj_w_doc_error`,
  `obj_w_soft_violation`, `obj_w_hard_violation` — each sub-objective's
  contribution per step. Useful for inverse-RL: at each step you can
  see which `J_i` is binding for each persona.
* Envelope clamp record: `envelope_clamped_*`.
* Per-module heat flows (GJ/h): `q_ambient_loss`, `q_fuel_heating`,
  `q_air_cooling`, `q_material_heat_sink`, `q_gas_flow_exchange`,
  `q_calcination_kinetics`.

Load with `pandas.read_parquet("demonstrations/balanced__daily_cycle.parquet")`.

These files are *reproducible*: re-running `python -m generate_demos`
with seed 0 produces output identical to within `rtol=1e-12`. Tests
assert this on every CI run.

## Operating envelope

Default action clamps in `envelope.Envelope`, chosen ±~30 % around the
MOK plant operating range. Outside these the simulator's calibration is
not validated.

* `material_flow ∈ [90, 180] t/h`
* `pc_fuel_power ∈ [50, 140] GJ/h`
* `fan_speed ∈ [50, 100] %`

Actions outside the envelope are **clamped, not rejected**. The first
clamp emits a warning; every step's clamp record is in `info["clamped"]`.
Treat clamping as an "infeasible action requested" signal — distinct from
"undesired action".

## Stability contract

The simulator is verified bounded, NaN-free, and settling under twelve
open-loop scenarios at `dt = 5 min`: hold-nominal, ±20 % step on each of
the three controls, all-controls combined, fan saturation, fuel
saturation, and zero-fuel cooldown. See `tests/test_stability.py` for the
exact contract. The Jacobian-based stability penalty is `0` at the
shipped parameters — every grid point clears a 0.05/h damping margin on
the linearised system.

If a parameter change ever breaks any scenario, CI fails and the change
has to be approved deliberately. The contract gates the package's
default config; if you customise, you re-validate.

## Extension hooks

* **Different parameters**: pass a custom `SimulationConfig` to
  `ProcessEnv(config=...)`.
* **Different envelope**: `ProcessEnv(envelope=Envelope(...))`.
* **Different task**: `ProcessEnv(task=ControlTask(...))`.
* **Different operator**: write your own — the env contract is just
  `reset` / `step`. The reference operator is a 200-line module; copy
  and modify.
* **Different schedule**: `Schedule` is a `dataclass` with a list of
  `(t_min, flow_t_per_h)` waypoints and a `ramp_starts` list for
  feedforward. Roll your own.
* **New heat-flow module**: implement the `HeatFlowModule` Protocol in
  `heat_transfer_model.py` and append to `HeatTransferSimulator.modules`.

## Caveat: operators may not be optimisers

Before reading the rest, an honest framing point. `Objective(weights)`
treats the operator as if they're optimising some `J(w)`. **Real
operators often aren't.** They follow procedures, habit, or implicit
constraints — and inverse-RL methods will silently fit *some* `w` to
their behaviour even when no coherent `w` was ever being optimised.

So treat `Objective` as **one candidate hypothesis**, not ground truth.
If your method recovers a `w` that, when maximised in the simulator,
produces actions wildly different from observed operator actions, the
operator probably isn't a J-optimiser. That's information.

Two interfaces in this package don't require the operator to be an
optimiser — they're the ones to lean on if the J-optimisation
hypothesis fails:

- `ReferenceOperator.accept_or_override(obs, schedule, t, suggested_action)`
  → `(committed_action, accepted)`. The suggestion-loop interface from
  the project brief. Train a policy whose suggestions converge toward
  acceptance — works whether or not the operator is an optimiser.
- `ReferenceOperator.preference(traj_a, traj_b)` → `{-1, 0, +1}`. A
  pairwise comparison oracle backed by the persona's *private*
  objective (which the student doesn't see). Modern preference-based
  RL (PEBBLE, RLHF-style) fits a reward model from comparisons without
  ever assuming the operator has a coherent `J`.

Behaviour cloning is also a defensible choice — predict
`action | state` from demos, flag uncertainty, defer to operator. No
optimality assumption.

## How this maps onto your three named problems

* **Scaling problem** (automate weight tuning of `w` and `θ`). The
  `Objective(weights)` class makes the weights `w` first-class. Each
  demonstration parquet records `obj_w_*` columns showing each
  sub-objective's contribution per step. An inverse-RL or
  preference-learning method can fit `w` so that *each persona's
  observed actions look near-optimal under their own `w`*. Personas
  produce visibly different actions (compare `cautious__daily_cycle`
  with `aggressive__daily_cycle`), which is what makes this learnable.
  See the caveat above — this assumes the operator is an optimiser.
  If your method finds the recovered `w` doesn't predict subsequent
  operator actions well, switch to preference learning via
  `operator.preference`, which doesn't make that assumption.
* **Staleness problem** (labels and policy drift apart). In a real
  plant this is hard because the data and the policy live in different
  systems. In the sim you can *induce* drift directly: mutate a
  parameter mid-trajectory (e.g. `env.config.calcination_kinetics.
  effective_pre_exponential *= 0.8` to model a fouled refractory),
  then test whether your algorithm detects the divergence between its
  cached `w` and the new optimum.
* **Validation problem** (offline check that a candidate is good
  enough). Run K episodes of any candidate policy π in the sim, sum
  `objective_total` from `info["task"]` (or roll your own from the
  `TaskMetrics` fields), and compare against the persona baselines.
  No throughput limit.

## On *acceptability* vs *action quality*

You asked the right question. The sim is the right tool because it
*disentangles* the two:

* `J(w)` is **action quality** under your assumed weights — computed
  by the simulator. Note: not ground truth — *one candidate*.
* The persona's chosen action is **acceptability** — what a
  human-shaped policy would do.
* `accept_or_override` lets you score a third quantity directly:
  **what fraction of your policy's suggestions does the operator
  accept?** That's the cleanest measurement of acceptability.

You can train a behaviour-cloning policy on persona demos (acceptability
baseline), an RL policy that maximises `J(w_default)` (one candidate
quality target), and a preference-learning policy that infers `w` from
the `preference` oracle then optimises against it. The gaps between
these policies tell you different things:

- BC vs RL gap: how much does optimising the modelled `J` diverge from
  copying the operator? (Could mean operator isn't optimising J, or
  could mean BC is overfitting noise.)
- BC vs preference-learner gap: do pairwise comparisons recover
  something more or less than what action data alone reveals?
- Preference-learner vs RL with default weights: is the recovered `w`
  meaningfully different from your starting hypothesis?

Each gap is a measurement, not a failure. The interesting research
isn't in any single algorithm winning — it's in characterising the
gaps.

## Honest limitations

* No cooler / kiln dynamics — only the precalciner tower.
* No sensor noise, no measurement delay. Add your own if your research
  needs it (1 line of post-processing on each `step` observation).
* Parameters fit on a single plant's 2024 data. Real plants vary.
* No quality observables beyond DoC (no free CaO, no clinker phase
  composition).
* No process disturbances beyond exogenous `material_flow`. Adding
  ambient temperature drift / fuel calorific value variation is a few
  lines if your research needs stochastic disturbances.
* The personas share control structure (PI + safety + feedforward) and
  differ only in tuning. They embody *different operating preferences*,
  not *different control architectures*.
* No preference labels. Designing the preference structure is your
  research.

## Project layout

```text
cement_pc_sim/
  process_env.py        # ProcessEnv: reset / step
  envelope.py           # action clamping
  task.py               # control task definition
  operator.py           # reference operator
  schedules.py          # exogenous material-flow schedules
  steady_state.py       # precomputed steady-state lookup
  heat_transfer_model.py # the physics
  steady_states.json    # precomputed grid (regenerate with steady_state.main)
  generate_demos.py     # regenerate demonstration parquets
  example.py            # runnable example with plots
  demonstrations/       # checked-in trajectory parquets
  tests/                # stability + API + operator contracts
```

## Citation / contact

Generated for an academic project on imitation- and preference-learning
for industrial process control. Contact Carbon Re via the project
sponsor.
