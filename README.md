# Bio-Inspired Sensorimotor Coordination in Robotics

Preliminary work in progress for a Master's project supervised by [Dr Arsen Abdulali]

## Overview

This Python simulation project explores robotic locomotion by comparing a trained Hopf oscillator central pattern generator (CPG) with an echo state network (ESN), a form of reservoir computing. The simulation entry points support the Gymnasium MuJoCo environments `Ant-v5` and `Swimmer-v5`. The project uses machine learning algorithms to investigate the mathematics and principles behind these approaches.

## Background

Central pattern generators are rhythmic motor-pattern generators inspired by biological neural circuits. Hopf oscillators can produce rhythmic signals for locomotion, with oscillator networks coordinating multiple actuators.

Reservoir computing uses a recurrent network whose internal weights are fixed; learning is concentrated in a trained output readout. An ESN is one common reservoir-computing architecture.

## Repository structure

- [`src/controllers/`](src/controllers/): controller interfaces and CPG and reservoir controllers.
- [`src/models/`](src/models/): CPG and ESN model implementations and tuning/visualisation code.
- [`src/simulations/`](src/simulations/): controller runner, experiment runner, viewer, examples and surface benchmark.
- [`src/configs/`](src/configs/): Ant and Swimmer CPG configuration files.
- [`src/enviroments/`](src/enviroments/): Ant and Swimmer environment scripts (directory spelling as present in the repository).
- [`src/tests/`](src/tests/): controller, model and environment tests.
- [`src/docs/`](src/docs/): research notes, experimental design, methodology and controller architecture.
- [`results/csv/`](results/csv/): episode-level Ant and Swimmer controller tables and a surface runtime benchmark.
- [`results/logs/experiments.log`](results/logs/experiments.log): timestamped experiment run log.
- [`results/models/esn_hopf_best_weights.npz`](results/models/esn_hopf_best_weights.npz): saved ESN–Hopf weights.
- [`results/videos/`](results/videos/): recorded Ant and Swimmer simulation videos.
- [`results/esn_hopf_rho_sweep.csv`](results/esn_hopf_rho_sweep.csv): ESN spectral-radius (`rho`) sweep results, with test mean squared error reported for each tested `rho` value.
- [`.gitignore`](.gitignore): Git ignore rules.
- [`LICENSE`](LICENSE): project licence.
- [`README.md`](README.md): project overview and usage notes.

## Getting started

The single-episode entry point is `src/simulations/run_controller.py`. From the repository root, run a simulation with:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller cpg --steps 500 --seed 42
```

The runner also accepts `Swimmer-v5` and the `reservoir` controller. **Installation: TODO** — no requirements or packaging file is present, so the dependencies and installation steps cannot be specified here reliably.

### Technology Stack & Methodologies

| Technology / Method | Application |
|---|---|
| Python | Computational modelling, simulation development and experimental workflows |
| MuJoCo | Physics-based robotic simulation, environment modelling and locomotion experiments |
| NumPy | Numerical computation, matrix operations and mathematical modelling |
| Central Pattern Generators (CPGs) | Biologically inspired control architectures for rhythmic robotic locomotion |
| Reservoir Computing (Echo State Networks) | Recurrent neural network architectures for adaptive sensorimotor control |
| Machine Learning Algorithms | Learning-based control, adaptation and evaluation of robotic behaviour |
| Intelligent Systems | Investigating biologically inspired intelligence, sensory feedback and autonomous control |
| Engineering Mathematics | Mathematical modelling, dynamical systems and analysis of sensorimotor coordination |
| Experimental Simulation | Evaluating controller performance across different robotic environments |
| Performance Metrics | Quantitative analysis of reward, displacement, velocity and control effort |


## Roadmap

- **Planned:** complete full testing by the end of December 2026.
- **Planned:** pursue hardware implementation with an undergraduate student from March to September 2027
## Licence and acknowledgements

See [`LICENSE`](LICENSE) for the project licence. The work is supervised by [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).
