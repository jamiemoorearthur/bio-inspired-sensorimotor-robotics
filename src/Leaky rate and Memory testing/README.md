# Leaky rate and memory experiment

From the repository root, run `python "src/Leaky rate and Memory testing/run.py"`.
Controllers receive the robot observation. Condition labels are used only by
`envs.py` to construct the physical environment and by the evaluation CSV log.

Training conditions are flat Ant and low-viscosity Swimmer at seed 42. Sloped
and rough Ant plus medium and high viscosity Swimmer are held out. CPG and ESN
use the same population search and exactly `TRAIN_EVALS` rollouts for each
robot and leak/memory setting. Defaults are in `config.py`.
