"""All experiment constants. Freeze before collecting any result."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
SEED = 42
TRAIN_EVALS = 12
TEST_EVALS = 10
MAX_STEPS = 500
POPULATION = 6
GENERATIONS = 2
ELITE_COUNT = 2
INITIAL_STD = 0.35
MIN_STD = 0.05
ESN_RESERVOIR_SIZE = 64
ESN_SPECTRAL_RADIUS = 0.9
ESN_INPUT_SCALE = 0.5
LEAK_RATES = (0.1, 0.5, 0.9)
MEMORY_RATES = (0.1, 0.5, 0.9)
CPG_DT = 0.01
CPG_AMPLITUDE = 0.5
CPG_FREQUENCY = 1.0
OPTIMIZER_DECAY = 0.7
EVAL_SEED_OFFSET = 0
CPG_PARAMETER_COUNT = 2
VIDEO_LEAK_RATE = 0.5
VIDEO_MEMORY_RATE = 0.5
VIDEO_FPS = 30
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
VIEWER_POLL_SECONDS = 0.01
KEYPAD_FIRST_KEY = 321
KEYPAD_LAST_KEY = 324
KEYPAD_START_KEY = 257
VIDEO_CONDITIONS = {
    "ant": (
        ("flat", 0.0, "flat"),
        ("slope", 0.15, "slope"),
        ("rough", 0.3, "rough"),
        ("flat", 0.0, "flat baseline repeat"),
    ),
    "swimmer": (
        ("low", 1.0, "low viscosity"),
        ("medium", 1.5, "medium viscosity"),
        ("high", 2.0, "high viscosity"),
        ("low", 1.0, "low viscosity baseline repeat"),
    ),
}
CONDITIONS = (
    ("ant", "flat", 0.0),
    ("ant", "slope", 0.15),
    ("ant", "rough", 0.3),
    ("swimmer", "low", 1.0),
    ("swimmer", "medium", 1.5),
    ("swimmer", "high", 2.0),
)
