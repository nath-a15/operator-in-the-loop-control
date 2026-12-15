# cement_pc_sim — Getting Started

A learning environment for **decision-support systems that align with human
operator preferences** in industrial process control. Built as a research
substrate for an MSc on imitation- and preference-learning, calibrated
against a real cement precalciner so the dynamics and operating envelope
are realistic without exposing any NDA-protected plant data.

For full reference, see `README.md`. This document is the narrative tour
and the recommended reading order.

---

## Install

```bash
# 1. Create a virtual environment (Python 3.10+)
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install the package
pip install .

# 3. (Optional) install gymnasium for the GymEnv wrapper (used by
#    Stable-Baselines-3, RLlib, cleanrl, PC-Gym style training loops)
pip install gymnasium

# 4. (Optional) install the plotting dependency for example.py
pip install matplotlib

# 5. (Optional) install pytest if you want to run the test suite
pip install pytest
```

That's it. Total install: ~30 seconds, no compilers, no external services.

## First run (~2 minutes)

```bash
python -m cement_pc_sim.example
```

This runs the `balanced` operator persona against the steady schedule for
4 simulated hours and writes `example_trajectory.png` showing temperature,
DoC, and operator actions. If you see the plot, the install worked.

If you also installed `pytest`, run the test suite to verify everything:

```bash
pytest --pyargs cement_pc_sim._internal.tests   # 90 tests in ~13 sec
```

---

## What this project is

A precalciner physics simulator + three reference operator personas + nine
demonstration trajectories + interfaces for human-in-the-loop control. It
gives you a controlled environment to develop and benchmark algorithms for
**inferring operator preferences from observed control behaviour**, in the
spirit of your project brief:

> *...the agent observes state-action trajectories from experienced operators,
> and uses imitation and preference learning to infer longstanding control
> practices. The system operates in a human-in-the-loop fashion: it suggests
> control actions and updates its policy based on which suggestions are
> accepted or overridden, thus gradually aligning automation with real
> operator practice rather than heuristic reward functions.*

The simulator is calibrated against 2024-2025 plant steady-state data
(the simulator's fixed points match real plant operation within ±15 °C
and ±0.06 DoC). The operators are synthetic but each persona embodies a
trade-off that exists in real shift-pattern operation. The package
provides three orthogonal interfaces to query the operator (`act`,
`accept_or_override`, `preference`) so you can choose the epistemic
commitment that matches your method.

---

## How your original ask maps onto this package

You listed seven things you expected to receive. Here's where each lives:

| Your priority | Where it is |
|---|---|
| State variables (10/10) | `Observation` in `process_env.py` — per-stage temps, DoC, CO₂, sim time. |
| Action space (10/10) | `Action` in `process_env.py` — material_flow, pc_fuel_power, fan_speed (+ optional boundary inputs). |
| Hard constraints (8/10) | `ControlTask.t_pc_hard_limits` in `task.py` — surfaced per-step as `TaskMetrics.hard_violation`. |
| Expert rules (9/10) | `ReferenceOperator` in `operator.py` — multi-loop PI with safety handover and sparse feedforward, three persona presets. |
| Objective J = Σ wᵢ Jᵢ (9/10) | `Objective` in `task.py` — decomposed into specific_fuel, doc_error, soft_violation, hard_violation. **Documented as a *candidate* hypothesis, not ground truth** (see caveat below). |
| Labels (state→action) (7/10) | Nine parquet files in `demonstrations/` — three personas × three schedules. Every observation, action, sub-objective contribution, and heat-flow component logged per step. |
| Existing recommenders / "desired model" (6/10) | The three personas plus `accept_or_override` give you both a baseline policy and a query oracle. |

Your three named research problems also map directly:

- **Scaling problem** (automate weight tuning of `w`) → demos record per-step `obj_w_*` decompositions; `Objective.cost(metrics)` gives you the `J(w)` to fit against.
- **Staleness problem** → mutate `SimulationConfig` parameters mid-trajectory (one line) to simulate plant drift; test whether your algorithm detects the divergence.
- **Validation problem** → run K episodes in `ProcessEnv`, aggregate `info["task"]`, compare against persona baselines. No throughput limit.

---

## A caveat to read before anything else

The `Objective(weights)` framing assumes the operator is *trying to optimise*
some `J(w)`. **Real operators often aren't.** They follow procedures, habit,
implicit constraints. Inverse-RL methods will silently fit *some* `w` to
their behaviour even when no coherent `w` was being optimised — the math
works even when the assumption doesn't.

Two interfaces in this package don't require the operator to be an optimiser:

- `ReferenceOperator.accept_or_override(obs, schedule, t, suggested_action)` → `(committed, accepted)`.  The suggestion-loop interface from your brief.
- `ReferenceOperator.preference(traj_a, traj_b)` → `{-1, 0, +1}`. Pairwise comparison oracle.

Use these if you want your method to survive the operator-isn't-an-optimiser
critique. Behaviour cloning + uncertainty-driven querying also works — it
just describes operator behaviour rather than rationalising it.

---

## What you actually see when you unzip

```text
cement_pc_sim/
├── INTRO.md             ← this file
├── README.md            ← reference docs
├── example.py           ← runnable demo
├── __init__.py          ← public API re-exports
├── process_env.py       ← ProcessEnv: reset / step
├── task.py              ← ControlTask, Objective, TaskMetrics
├── operator.py          ← ReferenceOperator + 3 personas + accept/preference
├── schedules.py         ← exogenous material-flow schedules
├── envelope.py          ← action clamping
├── gym_env.py           ← GymEnv (PC-Gym / SB3 compatibility)
├── demonstrations/      ← 9 reproducible parquet files (the data you USE)
│   ├── balanced__steady.parquet
│   └── ...
└── _internal/           ← implementation details — look here only if extending
    ├── heat_transfer_model.py
    ├── stability_check.py
    ├── steady_state.py
    ├── steady_states.json
    ├── generate_demos.py
    └── tests/
```

**You only have to read what's at the top level.** The `_internal/`
folder is the engine room: physics, QA tooling, the pre-computed table
backing `reset()`, and the test suite. Everything in there is reachable
through the top-level public API; you'd only descend into it to extend
the simulator itself.

## Mapping the literature → this package

If you've already done the reading, here's where each method's substrate
lives in the package — saves you the discovery work.

| Paper / method | What it needs | Where it is in `cement_pc_sim` |
|---|---|---|
| **PC-Gym** (Tsay et al.) | A `gymnasium.Env` to plug into PC-Gym style training loops | `cement_pc_sim.GymEnv` — drop-in `gymnasium.Env` wrapping `ProcessEnv`. Action and observation spaces match the envelope. Compatible with Stable-Baselines-3, RLlib, cleanrl. |
| **Christiano et al.** (Deep RL from Human Preferences) | Pairwise labels of "which trajectory does the human prefer" | `ReferenceOperator.preference(traj_a, traj_b) → {-1, 0, +1}`. For the (suggestion, accepted) labels you noted are "natural pairs", use `ReferenceOperator.accept_or_override(...) → (committed, accepted)`. |
| **PEBBLE** | Unsupervised pre-training + experience relabeling on top of preference learning | Pre-training: roll out random policies in `GymEnv` (one line). Relabeling: standard against any reward model — no package change needed. |
| **Pref-GUIDE** | Time-window pairwise comparisons, robust to noise | `preference()` already operates on trajectory snippets — exactly the windowed-comparison shape. Use shorter trajectories for tighter windows. |
| **LAPP** (LLM-as-preference-labeller) | Trajectory pairs serialised for LLM consumption | Each demonstration is already a structured per-step record (parquet → DataFrame → easy to format as JSON for an LLM prompt). No package code needed; ~20-line helper at the student's end. |
| **Few-Shot Preference Learning** (MAML over rewards) | Multiple "tasks" with different dynamics for meta-learning | One physics calibration ships. For meta-learning across plants, you'd vary `SimulationConfig` parameters (e.g., perturb the refit values) to create task variants. Stretch goal. |
| **Shadow Mode RL** | An existing baseline policy (`π_b`) to run alongside the agent | `ReferenceOperator` *is* `π_b`. Q-compare it against your agent's action each step; pick the higher-Q action; log both for replay. |
| **CIRL** (PID-in-NN) | A PID controller with parameters an outer NN can retune online | Our `ReferenceOperator` is exactly a PI + safety + feedforward; `OperatorConfig.fuel_kp`, `fan_kp`, `safety_band_c`, etc. are the tunable parameters. Treat them as a state vector your outer NN updates. |
| **MPC + RL Synthesis** (survey) | An environment where both architectures can be benchmarked | `GymEnv` for RL; `ProcessEnv` directly for MPC (give it the next 10 steps' worth of inputs and let MPC solve). Same dynamics under the hood. |
| **Safe RL / CMDPs** | Hard constraints expressed in the env | `ControlTask.t_pc_hard_limits` + per-step `TaskMetrics.hard_violation`. Combine with `info["clamped"]` if you want to also penalise envelope clamps. CMDP-ready. |
| **PEPT** (RL warm-start for MPC) | A trained RL policy + an MPC outer loop | RL: train via `GymEnv`. MPC: any solver of your choice — give it `_step_in_place` style trajectories or build a linearisation around the operating point. Defer until you have a working RL policy. |
| **Inverse Optimal Control (IOC)** | Trajectories + a parameterised cost to fit | The 9 demo parquets contain (state, action) sequences plus `obj_w_*` decompositions. `Objective(weights)` is the parameterised cost. Linear assumption is a real limitation here (cement physics is non-linear) but the IOC framing gives you a starting point. |
| **Reverse World Models / Explainability** | Full state access + reverse-direction prediction | `ProcessEnv` exposes complete state per step plus `info["heat_flows"]` for physically-interpretable diagnostics. The substrate is here; the explainability work is on you. |
| **Digital Twin Calibration with MBRL** | Real plant data alongside the sim | Not applicable in this package (no plant data ships). If you later get plant trajectories, our refit script (`_internal/heat_transfer_model.py`) shows how parameter fitting works. |
| **Physics-based constraints on RL** | Interpretable physical quantities to constrain on | `info["heat_flows"]` per step (q_calcination, q_fuel, q_air_cooling, etc.) — these are the kind of human-readable physical signals this paper builds on. |

The package was deliberately structured to support most of the methods on
this list. Two interfaces (`accept_or_override` and `preference`) handle
the cases where you don't want to assume the operator is a J-optimiser —
which is the right framing if you're going down the Christiano / PEBBLE /
Pref-GUIDE / LAPP path.

## File-by-file tour, in reading order

### Layer 1 — Run the example, read these (~30 minutes)

| File | What it does |
|---|---|
| `INTRO.md` | This file. |
| `example.py` | Runnable trajectory demo with a 3-panel plot. **Run this first.** |
| `README.md` | Reference docs — schemas, contracts, extension hooks. |

### Layer 2 — User-facing API (~1 hour to skim, ~700 lines total)

| File | Public surface |
|---|---|
| `process_env.py` | `ProcessEnv.reset / step`, `Action`, `Observation`, `default_config`. The gym-style interface. |
| `task.py` | `ControlTask`, `TaskMetrics`, `Objective`, `score_step`, `NOMINAL_OPERATING_POINT`. The problem definition. |
| `operator.py` | `ReferenceOperator` with `act` / `accept_or_override` / `preference` methods, `OperatorConfig`, `PERSONAS`, `make_operator`. The three reference operators + their query interfaces. |
| `schedules.py` | `Schedule`, `schedule_steady`, `schedule_daily_cycle`, `schedule_ramps`. Exogenous material-flow schedules. |
| `envelope.py` | `Envelope`, `clamp_action`. Per-action operating ranges. |
| `gym_env.py` | `GymEnv` — a `gymnasium.Env` wrapper around `ProcessEnv` for use with PC-Gym / Stable-Baselines-3 / RLlib / cleanrl. Optional dependency on `gymnasium`. |

That's the entire surface area you need to know.

### Layer 3 — `_internal/` (read only if extending)

| File | Why it exists | When you'd touch it |
|---|---|---|
| `_internal/heat_transfer_model.py` | The physics — three-stage tower, six heat-flow modules, Arrhenius calcination kinetics with CO₂ equilibrium suppression. | Adding a new heat-flow module, adjusting parameters, or studying the dynamics. |
| `_internal/stability_check.py` | Diagnostic tooling: Jacobian extraction, eigenvalue analysis, contract scenarios. | Verifying a parameter change doesn't destabilise the simulator. |
| `_internal/steady_state.py` + `_internal/steady_states.json` | Precomputed steady-state lookup table. `ProcessEnv.reset` uses this for fast warm-starting. | If you change physics parameters, regenerate via `python -m cement_pc_sim._internal.steady_state`. |
| `_internal/generate_demos.py` | Regenerate the 9 demo parquets. Bitwise reproducible at fixed seed. | Only if you've changed personas or schedules. |
| `_internal/tests/` | Test suite (90 tests). | If you've changed anything that the tests cover. |

---

## Learn the problem by doing

Pick the path that matches what you want to claim in your thesis. Each
maps to one of your three named problems and one or more approaches.
Estimates assume full days, not part-time.

### Path A — Behaviour cloning + uncertainty-driven querying (week 1–3)

Honest about not assuming the operator is an optimiser. Closest to the
brief's "accept-or-override" framing.

1. Run `example.py`; inspect the plot.
2. Load `demonstrations/balanced__daily_cycle.parquet` into pandas; plot
   t_pc / doc_exit / actions side-by-side.
3. Train a small MLP or GP that predicts `action | observation` on a
   single persona's demos.
4. Run your BC policy in `ProcessEnv` for 24 sim-h. Compare the resulting
   trajectory to the demo.
5. Add an ensemble or a Gaussian process around your BC to estimate
   prediction uncertainty. When uncertainty is high in some state,
   propose an action and query `operator.accept_or_override(...)`.
   Use the (suggestion, accepted) pairs as labelled training data.
6. Measure: as you collect more accept/override responses, does the
   acceptance rate rise? That's the alignment loop the brief describes.

**Thesis claim**: *"I built a control assistant that converges toward
operator practice via uncertainty-driven querying, on a calibrated
industrial control task."*

### Path B — Inverse-RL on the candidate J (week 1–4)

Your *Scaling Problem*. Be aware of the optimiser-assumption caveat.

1. Pick a persona; load all three of its parquets.
2. Implement maximum-entropy IRL or AIRL: fit `w` such that the persona's
   actions look near-optimal under `w`.
3. On a held-out chunk: under your fitted `w`, does maximising `J`
   reproduce the persona's actions?
4. Repeat for the other two personas. Compare three recovered `w`'s.
5. Stress: how does recovery accuracy scale with demo hours?

**Thesis claim**: *"I benchmarked four IRL methods on a realistic
industrial control task and characterised their sample efficiency and
weight-recovery error."*

**If your fitted `w` doesn't predict held-out actions even with infinite
data, that's a real result — it means the IRL hypothesis is wrong for
this operator. Pivot to Path C.**

### Path C — Preference-based RL (week 1–6)

Doesn't require operators to be optimisers. Closest to the brief's
"preference learning" framing.

1. Generate trajectory pairs by rolling out perturbations of a persona
   in the sim.
2. For each pair, ask `operator.preference(traj_a, traj_b)` — get ±1 / 0
   labels.
3. Train a reward model `r̂(s, a)` whose Bradley-Terry likelihood
   matches the preferences (PEBBLE-style).
4. Train an RL policy (PPO/SAC) against `r̂`.
5. Evaluate the trained policy in the sim against several criteria:
   aggregate `objective_total`, hard-violation count, persona-disagreement
   rate.
6. Compare three reward models trained on three personas — do they
   recover *different* reward landscapes? That's the inverse-preference-
   learning result.

**Thesis claim**: *"Pairwise comparison data, combined with a calibrated
industrial simulator, recovers operator-style policies that diverge in
ways consistent with operator personas — without ever assuming a
coherent operator objective."*

### Path D — Active querying via LLMs (week 4–8, after one of A/B/C)

Your secondary brief: "when the model is uncertain, LLMs can design
targeted A/B-style interventions."

1. Build a baseline (any of A/B/C above).
2. Instrument it to detect uncertain states (BC ensemble disagreement,
   posterior over `w`, reward-model variance, etc.).
3. When uncertain: prompt an LLM with the current observation + recent
   history + your model's beliefs. Ask the LLM to design a probe whose
   outcome would most reduce uncertainty.
4. Execute the probe in the sim; collect operator response via
   `accept_or_override` or `preference`; retrain.
5. Compare sample efficiency: how many fewer queries needed to reach a
   fixed acceptance rate vs random querying?

**Thesis claim**: *"LLM-designed probes improve sample efficiency in
operator-preference learning by N×."*

### Path E — Validation infrastructure (week 1–2, alongside any of A–D)

Your *Validation Problem*: automate offline check before deployment.

1. Define a fitness function: K episodes, aggregate `objective_total` +
   violations + persona acceptance rate.
2. Use it to score *any* candidate policy from any of the paths above.
3. Build a "deploy gate": new policy ships only if (a) better mean
   fitness than current and (b) no hard violations across N stress
   scenarios.
4. Document: this is exactly the missing infrastructure your brief
   describes — you've built the validation harness in the simulator.

**Thesis claim**: *"The validation problem is well-posed and tractable
when a calibrated simulator is available; here is the harness."*

---

## Honest limitations

The package is built for what could be shipped under NDA constraints. Real
plant data isn't included. Specifically:

- **The personas are synthetic.** Their *style* is data-derived (each
  embodies an operating mode that exists in real shift-pattern
  operation), but their PI gains and `private_objective` weights were
  chosen by hand. If your thesis needs to claim discoveries about real
  cement operators, this package alone can't get you there. With the
  package alone you can claim *methodology* contributions: algorithm
  benchmarking, sample-efficiency comparisons, sensitivity analyses.
- **No stochastic disturbances.** The world is deterministic given
  controls. Adding ambient temperature drift / fuel calorific variation
  is one or two lines on top of `ProcessEnv.step`.
- **No sensor noise / measurement delay.** Add post-processing on each
  `obs` if your research requires partial observability.
- **No cooler / kiln dynamics.** Just the precalciner tower.
- **Single physics calibration.** Real plants vary; ours is calibrated
  to one plant's 2024-2025 data.
- **No quality observables beyond DoC.** No free CaO, no clinker phase
  composition.
- **The personas share control architecture (PI + safety + feedforward).**
  They differ only in tuning and private weights.

---

## What's *not* overwhelming about this

The user-facing API is **five files at the top level, ~700 lines total**.
Everything else lives under `_internal/` and you don't have to read it.

```text
process_env.py    # ProcessEnv.reset / step
task.py           # ControlTask, Objective, TaskMetrics
operator.py       # ReferenceOperator + 3 personas + accept_or_override + preference
schedules.py      # 3 material-flow schedules
envelope.py       # action clamping
```

Plus one runnable example (`example.py`), the reference (`README.md`),
and this file. **Total visible at top level: ~10 things.** For a thesis-
scale project that gives you a calibrated industrial simulator +
reference operators + preference oracles + a validation harness, that's
compact. Cartpole-grade complexity, cement-plant-grade fidelity.

---

## Where to ask for help

- Reference docs: `README.md`
- Test suite as worked examples: `tests/`
- Run-and-inspect: `python -m cement_pc_sim.example`
- For Carbon Re-specific questions about operator behaviour or what real
  plant operation looks like, contact the project sponsor.
