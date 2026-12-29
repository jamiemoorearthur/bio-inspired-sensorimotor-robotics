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
| 1 | Delete misspelled `_init_.py` (single underscores) in `src/tests/` and `src/controllers/` | `src/tests/_init_.py`, `src/controllers/_init_.py` | ⬜ |
| 2 | Rename `test_simulation 1.py` → `test_simulation_1.py` to remove the space | `src/simulations/test_simulation 1.py` | ⬜ |
| 3 | Defer `import mujoco.viewer` from module top-level to the functions that need a display (`_toggle_ant`, `build_figure`) so `--check` works headless | `src/models/cpg_realtime.py` | ⬜ |
| 4 | Remove the redundant first `cost()` call in `_animation_frame()` (result was immediately discarded) | `src/models/cpg_realtime.py` | ⬜ |
| 5 | Add a `__main__` guard to `run_experiments.py` that explains the `-m` flag requirement when run as a bare script | `src/simulations/run_experiments.py` | ⬜ |
| 6 | Populate `test_cpg.py`, `test_reservoir.py`, and `test_environments.py` with shape, bounds, reset, and environment smoke tests | `src/tests/test_cpg.py`, `test_reservoir.py`, `test_environments.py` | ⬜ |
| ✓ | **Gate:** `python -m pytest src/tests/ -v` all green **and** `python src/models/cpg_realtime.py --check` all PASS | — | ⬜ |

Once the gate passes, the gait pattern is validated: the coupled Hopf trot check confirms phase locking below 0.05 π radians after 20 s, and the CPG/reservoir unit tests confirm all controllers produce legal actions.

## License

See [LICENSE](LICENSE). The project is supervised by [Dr Arsen Abdulali](https://www.linkedin.com/in/arsen-abdulali/).
