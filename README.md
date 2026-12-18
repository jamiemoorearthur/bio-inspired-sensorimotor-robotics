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

The project is organised around three linked milestones, working towards the **IROS 2027 conference paper submission deadline in March 2027**.

| Deadline | Milestone | Main activities and deliverables |
|---|---|---|
| **By 31 December 2026** | **Design engineering and custom framework** | Finalise the system architecture and custom experimental framework for closed-loop sensorimotor control; define the ESN observation-to-action pathway using the existing MuJoCo observation vector; complete the controller integration design, configuration structure, simulation workflow, logging and performance-measurement pipeline. Establish a reproducible framework for testing the robot without adding a separate input channel. |
| **January 2027** | **State-of-the-art review and conference paper write-up** | Develop the state-of-the-art (SOTA) review covering CPG-based locomotion, reservoir computing / ESNs, sensory feedback and adaptive sensorimotor coordination. Write the conference-paper draft for IROS 2027, including the research problem, motivation, related work, methodology, custom framework and experimental design. Incorporate available simulation results and clearly identify any remaining experiments. |
| **March 2027** | **IROS 2027 paper submission** | Complete the experimental evaluation, consolidate quantitative and qualitative results, refine the discussion and limitations, finalise figures and references, and submit the conference paper by the March 2027 deadline. |

### Work packages towards the milestones

1. **Custom framework and design engineering — December 2026**
   - Finalise the closed-loop architecture connecting MuJoCo observations, ESN recurrent state, readout and actuator commands.
   - Integrate the trained ESN readout into the MuJoCo reservoir controller, ensuring observation and action dimensions match each robot environment.
   - Retain the existing environment observation vector as the feedback input; do not introduce an additional independent sensor channel.
   - Establish reproducible configurations, simulation execution, logging, video capture and CSV performance reporting.
   - Verify the framework through controlled simulation tests and document its design decisions.

2. **State of the art and paper development — January 2027**
   - Review biological motor control, CPG architectures, reservoir computing, ESN temporal dynamics and closed-loop sensory feedback.
   - Position the research gap and contribution in relation to existing bio-inspired locomotion and adaptive control literature.
   - Draft the IROS 2027 conference paper: abstract, introduction, related work, problem formulation, system architecture, methodology and experimental protocol.
   - Integrate the results available at that stage, while distinguishing completed findings from planned or ongoing experiments.

3. **Experimental completion and submission — February to March 2027**
   - Run repeated-seed comparisons between CPG, untrained reservoir baseline and trained ESN feedback controller.
   - Test response to changes in the robot's observed state and suitable perturbations, assessing whether closed-loop feedback supports adaptive behaviour.
   - Analyse reward, displacement, velocity, control effort, stability and repeatability.
   - Finalise plots, tables, results, discussion, limitations and references.
   - Complete internal review and submit by the IROS 2027 March 2027 paper deadline.

The roadmap is a target plan. The current repository state documents the implemented baseline simulation pipeline and the separate Hopf-sequence ESN readout-training workflow; trained ESN integration and demonstrated adaptive MuJoCo performance remain development and evaluation tasks.

## About the Research

This research investigates how biologically inspired control architectures can support **sensorimotor coordination and adaptive robotic locomotion**. It focuses on the integration of Central Pattern Generators (CPGs) and Echo State Networks (ESNs) within a closed-loop control framework, using physics-based MuJoCo simulations.

The central research aspect is to examine how an ESN can process the robot's existing sensory observations over time and use its recurrent dynamics to inform actuator control. Rather than introducing an additional manually defined input channel, the approach reuses the observation vector already provided by the simulation environment. This enables investigation of how sensory feedback, temporal state and learned control outputs may contribute to coordinated and adaptive locomotion.

The research combines computational neuroscience concepts, dynamical systems, reservoir computing, robotics and engineering mathematics. The CPG provides a biologically inspired rhythmic-control baseline, while the ESN offers a recurrent learning architecture for processing time-dependent sensory information. Their performance is evaluated through controlled simulation experiments, with attention to locomotion behaviour, stability, displacement, velocity, reward and control effort.

The wider objective is to contribute to the understanding and engineering of bio-inspired sensorimotor systems, and to assess the potential of recurrent neural architectures for adaptive robotic control.

**Research supervisor:** [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).

## Licence

See [LICENSE](LICENSE) for licensing information.
