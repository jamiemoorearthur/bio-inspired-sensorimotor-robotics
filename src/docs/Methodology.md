# Methodology: CPG and ESN Controllers in MuJoCo

## Aim and research question

This simulation study compares central pattern generator (CPG) and echo state
network (ESN) controller implementations for locomotion in Gymnasium MuJoCo
Ant-v5 and Swimmer-v5. The research question is: how do the repository's CPG
and reservoir-controller baselines perform on these two tasks under the
recorded seeds and simulated surface profiles? The experiment runner labels
the reservoir controller as an untrained, random-readout ESN baseline
(`src/simulations/run_controller.py`, `src/simulations/run_experiments.py`).
The results therefore do not compare a trained locomotion ESN policy with a
trained CPG policy.

## Robots and environments

| Setting | Repository value | Source |
|---|---|---|
| Ant task | `Ant-v5`; reset seed `42`; maximum episode loop `500` steps | `src/configs/ant_cpg.yaml`, `src/enviroments/test_ant.py` |
| Swimmer task | `Swimmer-v5`; reset seed `42`; maximum episode loop `500` steps | `src/configs/swimmer_cpg.yaml`, `src/enviroments/test_swimmer.py` |
| CPG YAML values for either robot | amplitude `0.5`, frequency `1.0`, `8` oscillators | `src/configs/ant_cpg.yaml`, `src/configs/swimmer_cpg.yaml` |

The environment scripts are standalone smoke examples. They create the stock
Gymnasium task, sample random actions, and close the environment at a terminal
or truncated transition (`src/enviroments/test_ant.py`,
`src/enviroments/test_swimmer.py`). The main runner creates stock task IDs
directly (`src/simulations/run_controller.py`). It does not load the YAML
files, so the YAML oscillator count is not used to construct its controller.
The `CPGController` instead sizes its output from the environment action space
(`src/controllers/cpg.py`, `src/controllers/base_controller.py`).

The surface benchmark builds temporary MuJoCo model variants. “Even” uses the
stock asset. Ant “uneven” adds raised boxes; Swimmer “uneven” adds course
obstacles, not uneven ground. Ant “sand” sets floor friction to
`0.25 0.05 0.01`; Swimmer “sand” sets viscosity to `5.0` and joint damping to
`2.0`. Ant “water” sets joint damping to `8.0` and floor friction to
`0.6 0.2 0.1`, without buoyancy; Swimmer “water” sets viscosity to `1.0`
from the asset's `0.1` setting (`src/simulations/benchmark_controller_surfaces.py`).
These are model proxies, not physical terrain or fluid trials.

## Hopf oscillator CPG

A Hopf oscillator has a stable limit-cycle radius. The standalone Hopf
demonstration uses Cartesian state `(x_i, y_i)` and the equations

```text
r_i² = x_i² + y_i²
dx_i/dt = α(μ - r_i²)x_i - ωy_i
dy_i/dt = α(μ - r_i²)y_i + ωx_i
ω = 2πf
```

Here, `μ` sets the squared target radius, `α` sets radial convergence, and
`f` is frequency in hertz (`src/models/CPG tuning.py`). That tuning script
uses forward Euler state updates and maps oscillator `x_i` to an actuator
command as amplitude times `x_i` (`src/models/CPG tuning.py`).

The interactive four-leg Hopf model uses polar state `(r_i, θ_i)` and couples
oscillators through target phase lags:

```text
dr_i/dt = α(μ_i - r_i²)r_i
dθ_i/dt = ω_i + k Σ_j r_j sin(θ_j - θ_i - φ_ij)
φ_ij = 2π(ψ_j - ψ_i)
output_i = r_i(1 + cos θ_i)
```

The coupling term pulls pairwise phase differences toward `φ_ij`; `k` controls
its strength. The interface provides trot, pace, bound, walk, and custom phase
presets. Its starting slider values are frequency `1.0` Hz, `μ = 1.0`,
`α = 5.0`, coupling `k = 1.0`, and integration step `0.005` seconds
(`src/models/cpg_realtime.py`). This is a separate interactive model. The CPG
used by `run_controller.py` is not this coupled Hopf implementation: it emits
independent sinusoids,

```text
action_i(t) = A_i sin(2π f_i t + φ_i)
```

with default amplitude `0.5`, frequency `1.0`, and `dt = 0.01` seconds; absent
explicit offsets, phases are evenly spaced over a cycle
(`src/controllers/cpg.py`). The controller does not use its observation to
adjust these commands, and it has no inter-oscillator coupling.

## ESN controller

An echo state network has a fixed recurrent reservoir and an output readout.
The `ReservoirController` default reservoir has `100` units, spectral radius
`0.9`, and input scale `1.0`; input weights are drawn uniformly from
`[-input_scale, input_scale]`. Reservoir weights are randomly initialized and
rescaled to the selected spectral radius. The state update is

```text
h_new = tanh(W_in observation + W_res h_old)
h = (1 - leak_rate)h_old + leak_rate h_new
action = tanh(W_out h)
```

`W_in` and `W_res` stay fixed after initialization. In the main MuJoCo
experiment, no readout weights are supplied, so `W_out` is a seeded random
readout, not a fitted policy (`src/controllers/reservoir.py`,
`src/simulations/run_controller.py`). The surface benchmark explicitly sets
reservoir size `100`, spectral radius `0.9`, and leak rate `0.3`
(`src/simulations/benchmark_controller_surfaces.py`).

The separate ESN–Hopf model in `src/models/esn_model_reservoir_computing.py`
uses `64` reservoir units, input weights uniform on `[-0.5, 0.5]`, leak rate
`0.3`, random seed `7`, and Ridge regularization `0.001`. For each spectral
radius, its input and recurrent reservoir weights are fixed while a Ridge
regression fits the readout to next-step Hopf position targets. The data are
split in time order with `70%` for training and `30%` for testing; the first
`1.0` second of the test segment is excluded from scoring
(`src/models/esn_model_reservoir_computing.py`). This artifact imitates a
generated Hopf signal. The standard MuJoCo runner does not load it.

The leak rate is implemented in `ReservoirController` as the blend between
previous and candidate reservoir state (`src/controllers/reservoir.py`). A
separate `LeakyESN` implementation also accepts `memory_rate`, which scales
the recurrent contribution before `tanh`; its configuration defines leak and
memory grids (`src/Leaky rate and Memory testing/leaky_esn.py`,
`src/Leaky rate and Memory testing/config.py`). That separate experiment is
not invoked by `src/simulations/run_experiments.py`, and its evaluation output
is not present under the repository's `results/` directory on this branch.

## Tuning: spectral-radius sweep

The ESN–Hopf script evaluates the following radius and held-out mean squared
error (MSE) pairs. The source CSV has columns `rho,test_mse`
(`results/esn_hopf_rho_sweep.csv`).

| Spectral radius (`rho`) | Test MSE |
|---:|---:|
| 0.70 | 1.838620961821554e-07 |
| 0.75 | 2.916981268168124e-07 |
| 0.80 | 4.553088632162222e-07 |
| 0.85 | 5.536091010549883e-07 |
| 0.90 | 5.144914510203441e-07 |
| 0.95 | 3.914127168043197e-07 |
| 1.00 | 2.8607224760986755e-07 |
| 1.05 | 2.3539439767484744e-07 |
| 1.10 | 2.0779138149732337e-07 |

The lowest MSE in this CSV is at `rho = 1.10`
(`results/esn_hopf_rho_sweep.csv`). The saved weights file records `rho = 0.7`
(`results/models/esn_hopf_best_weights.npz`). This conflicts with the sweep
table and the model-selection code, which saves the minimum-MSE model
(`src/models/esn_model_reservoir_computing.py`). The artifact needs to be
reconciled before it is described as the best sweep model.

## Experiment protocol

The single-episode command documented in the README is:

```bash
python -m src.simulations.run_controller --env Ant-v5 --controller cpg --steps 500 --seed 42
```

It selects Ant-v5, the CPG, a step cap of `500`, and seed `42`
(`README.md`, `src/simulations/run_controller.py`). The runner also accepts
Swimmer-v5 and the `reservoir` controller (`src/simulations/run_controller.py`).

The experiment runner defaults to one episode, `500` steps, and seed `42`.
The stored run log records a short batch with one episode, `3` steps, and seed
`42`, followed by a batch with `3` episodes per requested seed, a `500`-step
cap, and input seeds `[42, 43, 44]` (`src/simulations/run_experiments.py`,
`results/logs/experiments.log`). For repeated episodes, the runner derives the
episode seed as `seed + episode_index * len(seeds)`, producing the seed values
in the CSVs (`src/simulations/run_experiments.py`). The log records `36`
completed runs in the longer batch (`results/logs/experiments.log`). It does
not record the exact shell command used for that batch: **Not specified in repo**.

The surface benchmark documents this command:

```bash
python -m src.simulations.benchmark_controller_surfaces --steps 500 --seeds 42 43 44
```

The command and defaults are in `src/simulations/benchmark_controller_surfaces.py`.
The Hopf-target training and radius sweep documents
`python src/models/esn_model_reservoir_computing.py`
(`src/models/esn_model_reservoir_computing.py`).

## Metrics

The runner computes metrics in `src/simulations/run_controller.py`:

- **Reward:** sum of the environment rewards over completed steps.
- **Displacement:** final forward root position minus initial forward root
  position, using MuJoCo `qpos[0]`.
- **Velocity:** arithmetic mean of forward root velocity samples after each
  step, using MuJoCo `qvel[0]`.
- **Episode length:** number of environment steps actually completed, up to
  the requested step cap or an earlier terminal/truncated transition.
- **Control effort:** sum over steps of the squared actuator commands,
  `Σ_i action_i²`.

The surface benchmark additionally reports mean controller time, mean MuJoCo
step time, their combined per-step mean, and combined steps per second
(`src/simulations/benchmark_controller_surfaces.py`).

## Outputs

Files present under `results/`:

| File | Contents |
|---|---|
| `results/csv/ant_cpg.csv` | Ant CPG episode rows; columns are `experiment_id`, `environment`, `controller`, `controller_label`, `seed`, `reward`, `displacement`, `velocity`, `episode_length`, `control_effort`. |
| `results/csv/ant_reservoir.csv` | Ant reservoir episode rows with the same columns. |
| `results/csv/swimmer_cpg.csv` | Swimmer CPG episode rows with the same columns. |
| `results/csv/swimmer_reservoir.csv` | Swimmer reservoir episode rows with the same columns. |
| `results/csv/surface_runtime_benchmark.csv` | Surface, controller, seed, reward, displacement, contact, timing, termination, and truncation fields. |
| `results/logs/experiments.log` | Timestamped batch starts, episode outcomes, and completion counts. |
| `results/esn_hopf_rho_sweep.csv` | Spectral-radius and held-out MSE values. |
| `results/models/esn_hopf_best_weights.npz` | Compressed ESN–Hopf model arrays and metadata. Stored arrays include input weights `(64, 4)`, reservoir weights `(64, 64)`, readout weights `(4, 64)`, intercept `(4,)`, saved radius `0.7`, and Ridge alpha `0.001` (`results/models/esn_hopf_best_weights.npz`). |
| `results/videos/ant/ant_cpg_seed42.mp4` | Recorded Ant CPG episode. |
| `results/videos/ant/ant_reservoir_seed42.mp4` | Recorded Ant reservoir-baseline episode. |
| `results/videos/swimmer/swimmer_cpg_seed42.mp4` | Recorded Swimmer CPG episode. |
| `results/videos/swimmer/swimmer_reservoir_seed42.mp4` | Recorded Swimmer reservoir-baseline episode. |

The four episode CSVs are append-only in `run_experiments.py`. The log records
an initial `3`-step batch as well as the later `500`-step batch, so not every
row in those CSVs belongs to the longer batch (`src/simulations/run_experiments.py`,
`results/logs/experiments.log`).

## Controller inputs and label isolation

The runner passes the observation returned by `env.reset` or `env.step` to
`controller.act`; the controller interface accepts that observation and does
not accept a terrain or viscosity label (`src/simulations/run_controller.py`,
`src/controllers/base_controller.py`). Surface labels are selected by the
benchmark to create a temporary model and are written to its results rows
(`src/simulations/benchmark_controller_surfaces.py`). Thus the recorded
implementation does not pass condition labels to either controller.

## Reproducibility

The YAML files specify seed `42` and a maximum of `500` steps for both robot
configurations (`src/configs/ant_cpg.yaml`, `src/configs/swimmer_cpg.yaml`).
The runner passes each selected seed to Gymnasium `reset`; the reservoir uses
a local NumPy generator initialized from that seed
(`src/simulations/run_controller.py`, `src/controllers/reservoir.py`). The
stored experiment batch used input seeds `[42, 43, 44]`
(`results/logs/experiments.log`). The radius sweep uses NumPy seed `7`
(`src/models/esn_model_reservoir_computing.py`).

Installation status is unresolved. The README still says installation is
TODO and claims there is no requirements file (`README.md`), but the current
repository contains `requirements.txt`, pinning Gymnasium `1.4.0`, MuJoCo
`3.16.0`, and NumPy `2.2.6` (`requirements.txt`). No installation command is
given there. Other modules import packages not listed in that file, including
SciPy, scikit-learn, and Matplotlib (`src/models/cpg_realtime.py`,
`src/models/esn_model_reservoir_computing.py`).

## Limitations and open items

- The README calls the comparison a trained Hopf CPG versus ESN study, but the
  experiment runner constructs a sinusoidal CPG and an untrained random-readout
  reservoir baseline (`README.md`, `src/controllers/cpg.py`,
  `src/controllers/reservoir.py`, `src/simulations/run_controller.py`). The
  coupled Hopf interface and ESN–Hopf imitation model are separate code paths.
- The CPG YAML files are not read by the main runner. Their `8`-oscillator
  setting therefore does not establish the oscillator count used in the run
  (`src/configs/ant_cpg.yaml`, `src/configs/swimmer_cpg.yaml`,
  `src/simulations/run_controller.py`).
- The sweep CSV's minimum is at `rho = 1.10`, while the saved model records
  `rho = 0.7` (`results/esn_hopf_rho_sweep.csv`,
  `results/models/esn_hopf_best_weights.npz`). Reconcile the outputs.
- The README reports `48` preliminary runs but states that those values are
  not reproduced in the results; the experiment log instead records `36`
  completed episodes in its longer batch (`README.md`,
  `results/logs/experiments.log`). The surface benchmark is a separate set of
  profiles (`src/simulations/benchmark_controller_surfaces.py`).
- The stored CSVs include the short smoke batch because the experiment runner
  appends rows. Separate smoke and full-run data before using the CSVs for
  inference (`src/simulations/run_experiments.py`,
  `results/logs/experiments.log`).
- Three test modules are empty: `src/tests/test_cpg.py`,
  `src/tests/test_environments.py`, and `src/tests/test_reservoir.py`.
  `src/tests/test_controllers.py` checks action shapes and bounds; it does not
  establish locomotion performance.
- Complete installation instructions and dependency pins are open items.
  `requirements.txt` does not specify SciPy, scikit-learn, or Matplotlib
  (`requirements.txt`, `src/models/cpg_realtime.py`,
  `src/models/esn_model_reservoir_computing.py`).
- Terrain and fluid conditions are MuJoCo approximations, and the reservoir
  readout used in the main experiment is not trained. Broader replication and
  a trained locomotion policy remain open items
  (`src/simulations/benchmark_controller_surfaces.py`,
  `src/controllers/reservoir.py`).
