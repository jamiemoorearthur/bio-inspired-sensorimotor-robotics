# Leaky rate and memory experiment
From the repository root, run `python src/leak_rate_memory/run.py`.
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

## Automatic video demo

From the repository root, run `python src/leak_rate_memory/experiments.py`.
It trains one ESN per robot, then records four conditions per robot plus an
Ant environment-switching clip. Demo training uses the same 12 candidate
episodes per robot as the configured benchmark budget. Its objective includes
forward displacement and an activity bonus to discourage a stationary,
zero-action policy. The policy still receives only the robot observation.
Training JSON records measured displacement and action effort; the selected
direction can vary. No keypad input is needed. The MuJoCo viewer opens during
recording. Videos are grouped by robot in a new timestamped directory under
`results/videos/`.

## Staged visual test (no recording)

To inspect the learned ESN controller before recording videos, run from the
repository root:

```bash
python src/leak_rate_memory/visualize_esn.py
```

The Ant readout is optimized on the even baseline with forward displacement
as its selection objective for each reservoir size in
`ANT_VISUAL_RESERVOIR_SIZES` (from 4 through 100 units). Every size gets the
same seed and candidate budget. The comparison is printed before the selected
100-unit configuration is shown in the viewer. It reports reward,
displacement, mean squared action, and latest motor commands at progressive
step milestones configured in `config.py`. The ESN receives robot
observations only. No video or result files are saved. Close the viewer to
stop the current visualization.

At the end of a run, `experiments.py` prints the selected ESN configuration
for each robot and writes `training_summary.png` and `training_summary.json`
beside the videos. The printed value is the best shaped demo objective score,
not accuracy. It combines robot reward, displacement, and action activity;
Ant and Swimmer scores are not directly comparable. The reported leak and
memory rates are the fixed demo settings, not the result of a sweep. Pillow is
used to render the PNG chart (`pillow==11.3.0`).

The sequence is configured in `config.py` as even, uneven, water, and sand.
For Ant, uneven uses physical floor tiles, water enables MuJoCo fluid drag,
and sand changes floor friction and color. For Swimmer, uneven adds a
reversing water current over a visually uneven bottom; its stock model does not
collide with the bottom. The water condition raises fluid viscosity. The sand
condition uses a sandy bottom appearance and high-drag water, since Swimmer is
an aquatic model. These are demo conditions, not interchangeable physical
terrain models.

The runner changes scenes on a fixed schedule. Each policy receives only the
robot observation and returns motor actions. The runner does not pass terrain
or viscosity labels to either controller. The extra Ant ESN clip automatically
cycles through all four scenes while retaining the reservoir state.
