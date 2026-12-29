# Bio-Inspired Sensorimotor Robotics

MSc simulation project comparing central pattern generator (CPG) and echo state network (ESN) controllers for locomotion in Gymnasium MuJoCo's Ant-v5 and Swimmer-v5 environments. The repository contains multiple research prototypes; each runnable entry point is described below.

## Repository layout

- `src/controllers/` — shared CPG and reservoir controllers.
- `src/models/` — ESN-Hopf and interactive CPG model code.
- `src/simulations/` — single-episode runner, batch experiments, and surface benchmark.
- `src/configs/` — YAML controller configurations.
- `src/enviroments/` — legacy environment demonstrations (directory name retained as it exists in the project).
- `src/leak_rate_memory/` — leak/memory experiment code and its run notes.
- `src/tests/` — controller and environment checks.
- `scripts/` — standalone CPG tuning script.
- `notebooks/` — step-by-step CPG tuning notebook.
- `results/csv/`, `results/logs/`, `results/models/`, `results/videos/` — experiment tables, generated run logs, saved weights, and recordings.
- `src/docs/` — research notes, methodology, experimental design, and architecture documentation.

## Setup

Use Python 3.10 or newer. Create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running

Run one controller episode from the repository root:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller cpg --steps 500 --seed 42
```

Supported environment names are `Ant-v5` and `Swimmer-v5`; controllers are `cpg` and `reservoir`.

Run the four-condition comparison batch:

```bash
python -m src.simulations.run_experiments --episodes 1 --steps 500 --seeds 42
```

Run the standalone Hopf CPG parameter sweep:

```bash
python scripts/cpg_tuning.py
```

Open `notebooks/cpg_tuning_walkthrough.ipynb` from the repository root for its commented walkthrough. It loads the same tuning script rather than copying its implementation. The ESN video experiment breakdown is in `notebooks/experiments.ipynb`.

Run the staged Ant ESN visual check (compares baseline displacement from 4 to 100 reservoir units, then opens the 100-unit controller in MuJoCo; it does not record video):

```bash
python src/leak_rate_memory/visualize_esn.py
```

The full automatic video demo is a separate command: `python src/leak_rate_memory/experiments.py`.

## Results and reproducibility

Batch experiment CSVs are written to `results/csv/`, with progress and failures logged to `results/logs/experiments.log`. The exact settings, seeds, and interpretation of each study are documented in `src/docs/` and `src/leak_rate_memory/NOTES.md`. The experiment scripts resolve their default output directories relative to the repository or their configuration file, so they do not require machine-specific absolute paths.

## Project status

This is research software in progress. The CPG/ESN implementations in different folders are separate prototypes and may use different training methods and metrics. Consult the corresponding script and methodology notes before comparing results across them.

## Roadmap — December 31 milestone: gait pattern validation

The following six bugs were identified on 29 December 2026 and must be resolved before the gait pattern can be validated end-to-end. Tasks are listed in the order they should be completed; the final step is the green-test gate.

| # | Task | File(s) affected | Status |
|---|---|---|---|
| 1 | Delete misspelled `_init_.py` (single underscores) in `src/tests/` and `src/controllers/` | `src/tests/_init_.py`, `src/controllers/_init_.py` | 🟩 |
| 2 | Rename `test_simulation 1.py` → `test_simulation_1.py` to remove the space | `src/simulations/test_simulation 1.py` | 🟩 |
| 3 | Defer `import mujoco.viewer` from module top-level to the functions that need a display (`_toggle_ant`, `build_figure`) so `--check` works headless | `src/models/cpg_realtime.py` | 🟩 |
| 4 | Remove the redundant first `cost()` call in `_animation_frame()` (result was immediately discarded) | `src/models/cpg_realtime.py` | 🟩 |
| 5 | Add a `__main__` guard to `run_experiments.py` that explains the `-m` flag requirement when run as a bare script | `src/simulations/run_experiments.py` | 🟩 |
| 6 | Populate `test_cpg.py`, `test_reservoir.py`, and `test_environments.py` with shape, bounds, reset, and environment smoke tests | `src/tests/test_cpg.py`, `test_reservoir.py`, `test_environments.py` | 🟩 |
| ✓ | **Gate:** `python -m pytest src/tests/ -v` all green **and** `python src/models/cpg_realtime.py --check` all PASS | — | 🟩 |

Once the gate passes, the gait pattern is validated: the coupled Hopf trot check confirms phase locking below 0.05 π radians after 20 s, and the CPG/reservoir unit tests confirm all controllers produce legal actions.

## License

See [LICENSE](LICENSE). The project is supervised by [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).
Run the reservoir/ESN baseline:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller reservoir --steps 500 --seed 42
```

Open a live MuJoCo rendering window by adding `--render`:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller reservoir --steps 500 --seed 42 --render
```

Record a simulation rollout:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller reservoir --steps 500 --seed 42 --record-video
```

Run the ESN Hopf-readout training and spectral-radius sweep:

```bash
python src/models/esn_model_reservoir_computing.py
```

Run the four baseline experiment conditions:

```bash
python -m src.simulations.run_experiments --episodes 1 --steps 500 --seeds 42 43 44
```

## Technology Stack and Methods

| Technology / method | Application |
|---|---|
| Python | Simulation, controller implementation and experimental workflows |
| MuJoCo | Physics-based robot simulation |
| Gymnasium | Standardised environment, observation and action interfaces |
| NumPy | Numerical computation and recurrent-state updates |
| SciPy | Numerical optimisation and dynamical-systems tooling |
| Machine Learning| Central Pattern Generator (CPG) optimisation and fine-tuning for terrain-adaptive locomotion|
| Scikit-learn Ridge Regression | Training the ESN output readout |
| Central Pattern Generators (Hopf oscillators) | Biologically inspired rhythmic locomotion control |
| Reservoir Computing / Echo State Networks | Recurrent temporal processing of sensory observations |
| Spectral-radius tuning | Investigating reservoir dynamics and memory |
| Engineering mathematics | Dynamical systems, oscillator coupling and numerical integration |
| Experimental evaluation | Multi-seed comparison using reward, displacement, velocity and control effort |

## Research Roadmap and Key Milestones

The research roadmap progresses from **CPG-based gait generation and energy-penalised simulation** to ESN training and closed-loop sensorimotor evaluation, with the aim of preparing an **IROS 2027 conference paper for the March 2027 submission deadline**.

### Current progress — December 2026

**Current stage: implementing and simulating gait patterns using three CPG configurations, with an energy-penalised objective, ahead of ESN model training.**

The immediate research task is to establish and assess rhythmic gait generation across the three CPG approaches. Their gait patterns are being implemented and simulated in the robot environment, with penalised energy incorporated into the control/objective formulation. This CPG phase is intended to provide a baseline and inform the subsequent ESN training stage. The three CPG variants and their comparative results should be treated as in progress until implementation and evaluation are complete.

| Deadline | Milestone | Main activities and deliverables | Status |
|---|---|---|---|
| **By 31 December 2026** | **CPG gait implementation and custom simulation framework** | Implement and simulate gait patterns through three CPG configurations; apply an energy-penalised objective; inspect gait generation and simulation behaviour; establish reproducible experiments and metrics. Use these CPG trials as the foundation before training the ESN. | **In progress** |
| **January 2027** | **ESN training, state-of-the-art review and paper development** | Train and evaluate the ESN using the established CPG/gait workflow; develop the SOTA review on CPGs, reservoir computing/ESNs, energy-aware locomotion and sensorimotor feedback; draft the IROS paper with methodology, framework, experimental design and results available to date. | Planned |
| **February–March 2027** | **Experimental evaluation and IROS 2027 submission** | Complete trained-ESN integration and comparative experiments; analyse locomotion performance, energy/control effort, stability and repeatability; finalise figures, discussion, limitations and references; submit the conference paper by the March deadline. | Planned |

### Work packages and key milestones

1. **CPG gait generation and energy-penalised simulation — December 2026**
   - Implement the three CPG configurations for rhythmic robot gait generation.
   - Attempt and iterate on gait-pattern simulation in the MuJoCo robot environment.
   - Incorporate a penalised-energy term into the controller objective to account for energy/control cost alongside locomotion behaviour.
   - Compare gait outputs and simulation behaviour across the CPG configurations; record metrics and observations where available.
   - Stabilise the custom simulation workflow and establish a reproducible CPG baseline before commencing ESN model training.

2. **ESN training and state-of-the-art write-up — January 2027**
   - Use the CPG gait-generation phase as the basis for the next ESN training and integration stage.
   - Train the ESN readout and assess its performance; clearly separate training results from demonstrated closed-loop MuJoCo adaptation.
   - Review biological motor control, CPG architectures, reservoir computing, ESN temporal dynamics, energy-aware locomotion and sensory feedback.
   - Draft the IROS 2027 paper, including research motivation, related work, problem formulation, architecture, methodology and experimental protocol.
   - Incorporate results that have been validated, marking ongoing experiments transparently.

3. **Comparative evaluation and submission — February to March 2027**
   - Evaluate the CPG configurations against the trained ESN controller using consistent simulation conditions and repeated seeds where feasible.
   - Assess locomotion outcomes and energy/control-effort measures, alongside reward, displacement, velocity, stability and repeatability.
   - Test the ESN's use of the robot's existing environment observations for closed-loop control; do not claim adaptive performance until demonstrated experimentally.
   - Consolidate quantitative and qualitative results, figures, tables, discussion, limitations and references.
   - Complete internal review and submit the IROS 2027 conference paper by the March 2027 deadline.

**Progress note:** The immediate focus is currently the implementation and simulation of gait patterns across three CPG configurations with penalised energy. ESN model training follows this CPG development phase. The milestone statuses above distinguish current work from future targets; completed results will be reported only after they have been validated.

## About the Research

This research investigates how biologically inspired control architectures can support **sensorimotor coordination and adaptive robotic locomotion**. It focuses on the integration of Central Pattern Generators (CPGs) and Echo State Networks (ESNs) within a closed-loop control framework, using physics-based MuJoCo simulations.

The central research aspect is to examine how an ESN can process the robot's existing sensory observations over time and use its recurrent dynamics to inform actuator control. Rather than introducing an additional manually defined input channel, the approach reuses the observation vector already provided by the simulation environment. This enables investigation of how sensory feedback, temporal state and learned control outputs may contribute to coordinated and adaptive locomotion.

The research combines computational neuroscience concepts, dynamical systems, reservoir computing, robotics and engineering mathematics. The CPG provides a biologically inspired rhythmic-control baseline, while the ESN offers a recurrent learning architecture for processing time-dependent sensory information. Their performance is evaluated through controlled simulation experiments, with attention to locomotion behaviour, stability, displacement, velocity, reward and control effort.

The wider objective is to contribute to the understanding and engineering of bio-inspired sensorimotor systems, and to assess the potential of recurrent neural architectures for adaptive robotic control.

**Research supervisor:** [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).

## Licence

See [LICENSE](LICENSE) for licensing information.
