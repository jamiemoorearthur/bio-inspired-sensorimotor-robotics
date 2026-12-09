# Leaky rate and memory experiment
From the repository root, run `python "src/Leaky rate and Memory testing/run.py"`.
Controllers receive the robot observation. Condition labels are used only by
`envs.py` to construct the physical environment and by the evaluation CSV log.

Training conditions are flat Ant and low-viscosity Swimmer at seed 42. Sloped
and rough Ant plus medium and high viscosity Swimmer are held out. CPG and ESN
use the same population search and exactly `TRAIN_EVALS` rollouts for each
robot and leak/memory setting. Defaults are in `config.py`.

## Paired run results

The paired run produced 720 test episodes (10 seeds per test condition and
controller/hyperparameter combination). Mean episode rewards, pooled over the
leak/memory grid, were:

| Robot | Test conditions | CPG | ESN |
|---|---|---:|---:|
| Ant | slope, rough-surface proxy | 284.517 | 494.557 |
| Swimmer | medium, high viscosity | 22.117 | 16.048 |

For Swimmer, the highest pooled ESN setting was leak 0.1 / memory 0.1 (29.239);
results varied substantially across settings. Ant ESN reward was unchanged
across the tested leak/memory grid at the reported precision. These are
descriptive results from a small search budget, not evidence of statistical
significance. The rough condition is implemented as increased contact friction,
not a geometrically uneven floor.
