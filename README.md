# Bio-Inspired Sensorimotor Coordination: Closed-Loop ESN Control for Adaptive Robotic Locomotion

A computational robotics research project investigating biologically inspired locomotion and sensorimotor coordination through Central Pattern Generators (CPGs) and Echo State Networks (ESNs), using physics-based MuJoCo simulations.

## Research Overview

This project investigates how biologically inspired control architectures can support coordinated and adaptive robotic locomotion. It compares a Hopf-oscillator Central Pattern Generator (CPG) with reservoir computing, specifically an Echo State Network (ESN), across the Gymnasium MuJoCo `Ant-v5` and `Swimmer-v5` environments.

The current development focus is moving beyond open-loop rhythmic action generation towards **closed-loop sensorimotor control**: the simulated robot's existing environment observations are fed into the ESN at each control step, allowing the controller to respond to the robot's changing state. The intended design does not introduce an additional observation channel or manually supplied sensor input; it uses the observation vector already provided by the MuJoCo/Gymnasium environment.

## Current Research Progress

**Current stage:** ESN controller development and closed-loop sensory-feedback evaluation.

| Workstream | Progress | Current position |
|---|---|---|
| MuJoCo simulation environments | Implemented | Ant-v5 and Swimmer-v5 environments are supported through Gymnasium. |
| CPG baseline controller | Implemented | A Hopf-oscillator CPG controller provides the biologically inspired rhythmic-control baseline. |
| ESN / reservoir controller | Initial implementation | The reservoir controller receives the environment observation vector, updates its recurrent reservoir state, and generates actuator commands. Its current MuJoCo baseline uses a seeded random readout, not a trained task-specific policy. |
| Closed-loop sensory feedback | Control loop implemented; adaptive performance under evaluation | At each simulation step, the latest robot observation is passed to the controller, its action is applied to MuJoCo, and the next observation is returned. This reuses the existing observation input rather than adding another sensor channel.
| ESN readout training | Separate training workflow implemented | An ESN readout is trained using generated Hopf-oscillator sequences and Ridge regression, with a spectral-radius sweep. This demonstrates readout training but is not yet a MuJoCo-trained sensory-feedback policy. |
| Real-time simulation and visual feedback | Supported | The simulation runner supports live MuJoCo rendering, and recorded Ant and Swimmer rollouts are stored in the results directory. |
| Experimental evaluation | Initial runs and metrics available | Episode-level CSV results are recorded for CPG and reservoir baselines across Ant and Swimmer, including reward, displacement, velocity, episode length, and control effort. |
| Adaptive autonomous locomotion | In development | The next step is to connect a trained ESN readout to the live observation-action loop and test whether the robot can respond to changes in its own observed state without adding an extra input channel. |

### Closed-loop sensorimotor feedback

The intended control loop is:

```text
MuJoCo robot state
       |
       v
Environment observation (existing observation vector)
       |
       v
ESN input layer
       |
       v
Recurrent reservoir state / temporal memory
       |
       v
Trained readout
       |
       v
Actuator commands
       |
       v
MuJoCo physics update
       |
       +------> next observation ------> repeat
```

This is a closed-loop architecture: the robot's state is observed after each physics step, and the next control action is conditioned on that updated observation and the ESN's recurrent state. No separate manually added sensor input is required for this feedback pathway.

**Important distinction in the current implementation:** the MuJoCo `ReservoirController` already consumes the environment's observation at every control step, but its default readout is currently randomly initialised. The separate ESN training script learns a readout from synthetic Hopf-oscillator trajectories; those saved weights are not yet evidence of a trained, adaptive MuJoCo policy. The project is therefore evaluating the closed-loop pipeline and developing the trained ESN integration needed to demonstrate autonomous adaptation.

## Experimental Setup and Evaluation

The repository currently supports four baseline experiment conditions:

| Experiment | Robot environment | Controller |
|---|---|---|
| EXP-01 | Ant-v5 | CPG |
| EXP-02 | Ant-v5 | Reservoir / ESN |
| EXP-03 | Swimmer-v5 | CPG |
| EXP-04 | Swimmer-v5 | Reservoir / ESN |

Experiments can be repeated with different random seeds. The runner can display the MuJoCo simulation in a live window or record an episode as an MP4.

The experiment pipeline records:

- **Reward:** cumulative environment reward over an episode.
- **Displacement:** change in the robot's forward position.
- **Velocity:** mean forward velocity sampled during the episode.
- **Episode length:** number of simulation control steps completed.
- **Control effort:** cumulative squared actuator command magnitude.

Results are stored in `results/csv/`, experiment logs in `results/logs/`, and simulation recordings in `results/videos/`.

### Current evaluation status

Initial CPG and ESN/reservoir baseline runs have been exported for both robot environments. The existing reservoir CSVs are explicitly labelled **untrained/random ESN baseline**. These runs establish an initial comparison and help identify the limitations to address before evaluating a trained feedback controller.

The ESN training workflow also performs a spectral-radius (`rho`) sweep on generated Hopf-oscillator data and saves the selected readout weights. This is a controller-learning experiment on generated oscillator trajectories, not yet a direct evaluation of autonomous adaptation in the MuJoCo environments.

## Repository Structure

- `src/controllers/`: shared controller interface, CPG controller and reservoir controller.
- `src/models/`: Hopf CPG tools, ESN training, spectral-radius tuning and visualisation.
- `src/simulations/`: single-controller runner and multi-condition experiment runner.
- `src/configs/`: robot and controller configuration files.
- `src/enviroments/`: Ant and Swimmer environment test scripts (directory spelling retained as in the repository).
- `src/tests/`: controller, model and environment tests.
- `src/docs/`: research notes, experimental design, methodology and controller architecture.
- `results/csv/`: episode-level controller performance data and benchmark results.
- `results/models/`: saved ESN–Hopf readout and model weights.
- `results/videos/`: recorded Ant and Swimmer simulation rollouts.
- `results/esn_hopf_rho_sweep.csv`: held-out MSE results from the ESN spectral-radius sweep.

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run a single CPG simulation:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller cpg --steps 500 --seed 42
```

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
