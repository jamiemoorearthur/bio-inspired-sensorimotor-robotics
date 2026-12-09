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
| Closed-loop sensory feedback | Control loop implemented; adaptive performance under evaluation | At each simulation step, the latest robot observation is passed to the controller, its action is applied to MuJoCo, and the next observation is returned. This reuses the existing observation input rather than adding another sensor channel. |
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
| Scikit-learn Ridge Regression | Training the ESN output readout |
| Central Pattern Generators (Hopf oscillators) | Biologically inspired rhythmic locomotion control |
| Reservoir Computing / Echo State Networks | Recurrent temporal processing of sensory observations |
| Spectral-radius tuning | Investigating reservoir dynamics and memory |
| Engineering mathematics | Dynamical systems, oscillator coupling and numerical integration |
| Experimental evaluation | Multi-seed comparison using reward, displacement, velocity and control effort |

## Next Research Steps

1. Integrate the trained ESN readout into the MuJoCo reservoir controller, ensuring the readout dimensions and observation/action mappings match each robot environment.
2. Preserve the existing environment observation vector as the ESN input; do not add an independent sensor channel for the feedback experiment.
3. Expose and inspect the ESN's recurrent state and actuator outputs during live simulation to understand how sensory observations influence control.
4. Test whether the controller responds to changing robot observations and disturbances through the closed-loop interaction.
5. Compare the trained ESN against the CPG baseline and the untrained reservoir baseline across repeated seeds.
6. Evaluate reward, displacement, velocity, control effort, stability and repeatability; distinguish genuine adaptation from simply responding to instantaneous observations.
7. Consolidate the results, limitations and implications for biologically inspired sensorimotor coordination.

## Research Context

The project brings together computational modelling, biologically inspired robotics, recurrent neural networks and experimental analysis. It is supervised by [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).

## Licence

See [LICENSE](LICENSE) for licensing information.
