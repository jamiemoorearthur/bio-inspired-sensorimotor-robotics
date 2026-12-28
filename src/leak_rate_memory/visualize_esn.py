"""Train and inspect sensor-driven ESN policies without recording video.

Run from the repository root with::

    python src/leak_rate_memory/visualize_esn.py

For Ant, this compares readout searches at progressively larger reservoir
sizes on the even training scene, using forward displacement as the selection
objective. It prints the comparison and visualizes the selected 100-unit ESN
in MuJoCo at progressively larger step milestones. No condition label is
passed to the policy, and this script creates no video or result files.
"""
from __future__ import annotations

import time

import mujoco.viewer
import numpy as np

from config import (
    ANT_VISUAL_RESERVOIR_SIZES,
    ANT_VISUAL_TRAIN_STAGES,
    DEMO_EPISODE_STEPS,
    DEMO_TRAIN_POPULATION,
    ELITE_COUNT,
    ESN_INPUT_SCALE,
    ESN_SPECTRAL_RADIUS,
    INITIAL_STD,
    MIN_STD,
    OPTIMIZER_DECAY,
    SEED,
    VIDEO_LEAK_RATE,
    VIDEO_MEMORY_RATE,
    VIEWER_POLL_SECONDS,
    VISUAL_TEST_STEPS,
)
from envs import make_env
from experiments import (
    _evaluate_demo_candidate,
    _new_policy,
)


def _print_best_configuration(robot: str, training_record: dict) -> None:
    """Print the selected readout's fixed ESN settings and baseline score."""
    print(f"\nBest trained ESN configuration for {robot.title()}")
    print(f"  training condition: {training_record['training_condition']}")
    print(f"  seed / evaluations: {training_record['seed']} / "
          f"{training_record['train_evals']}")
    print(f"  reservoir size: {training_record['reservoir_size']}")
    print(f"  spectral radius: {ESN_SPECTRAL_RADIUS}")
    print(f"  input scaling: {ESN_INPUT_SCALE}")
    print(f"  leak rate: {VIDEO_LEAK_RATE} (fixed during this training run)")
    print(f"  memory rate: {VIDEO_MEMORY_RATE} (fixed during this training run)")
    print(f"  selection objective: {training_record['objective']}")
    if training_record["objective"] == "maximize forward displacement":
        print(f"  best baseline displacement: "
              f"{training_record['train_displacement']:.6g} m")
    else:
        print(f"  selected shaped objective: "
              f"{training_record['train_reward']:.6g}")
    if training_record["objective"] != "maximize forward displacement":
        print(f"  baseline displacement: "
              f"{training_record['train_displacement']:.6g} m")
    print(f"  mean squared action: "
          f"{training_record['mean_squared_action']:.6g}")
    print("  readout: trained for this robot; actions use observations only")


def _train_ant_for_displacement(
    seed: int,
    reservoir_size: int,
) -> tuple[np.ndarray, dict]:
    """Search one Ant readout using even-scene displacement as objective."""
    env = make_env("ant", "even")
    try:
        env.reset(seed=seed)
        dimension = env.action_space.shape[0] * reservoir_size
    finally:
        env.close()

    # A seeded cross-entropy style search evolves the readout. Each candidate
    # uses the same baseline environment and reset seed, so displacement is
    # compared under the same training condition.
    rng = np.random.default_rng(seed)
    mean = np.zeros(dimension, dtype=np.float32)
    std = np.full(dimension, INITIAL_STD, dtype=np.float32)
    best_parameters = mean.copy()
    best_displacement = -np.inf
    best_effort = 0.0
    evaluations = 0

    stage_checkpoints = set(ANT_VISUAL_TRAIN_STAGES)
    stage_index = 0
    generation = 0
    while evaluations < ANT_VISUAL_TRAIN_STAGES[-1]:
        generation += 1
        population = [mean.copy()]
        population.extend(
            mean + std * rng.normal(size=dimension)
            for _ in range(DEMO_TRAIN_POPULATION - 1)
        )
        scored = []
        for candidate in population:
            _, displacement, effort = _evaluate_demo_candidate(
                "ant", candidate, seed, reservoir_size
            )
            evaluations += 1
            scored.append((displacement, effort, candidate))

        # Forward displacement is the ranking objective. The old activity
        # bonus is deliberately not used to choose this Ant readout.
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored[0][0] > best_displacement:
            best_displacement = float(scored[0][0])
            best_effort = float(scored[0][1])
            best_parameters = scored[0][2].copy()
        mean = np.mean([item[2] for item in scored[:ELITE_COUNT]], axis=0)
        std = np.maximum(std * OPTIMIZER_DECAY, MIN_STD)
        if evaluations in stage_checkpoints:
            stage_index += 1
            print(
                f"Ant {reservoir_size}-unit search stage {stage_index}/"
                f"{len(ANT_VISUAL_TRAIN_STAGES)}: candidates={evaluations}, "
                f"best displacement so far={best_displacement:.6g} m"
            )

    return best_parameters, {
        "robot": "ant",
        "controller": "esn",
        "training_condition": "even",
        "seed": seed,
        "train_evals": evaluations,
        "reservoir_size": reservoir_size,
        "train_displacement": best_displacement,
        "mean_squared_action": best_effort / DEMO_EPISODE_STEPS,
        "objective": "maximize forward displacement",
    }


def _visualize_stages(robot: str, parameters: np.ndarray) -> None:
    """Show live ESN control and report diagnostics at each step milestone."""
    # "even" selects the baseline physical model in envs.py. The label is
    # deliberately not passed to policy.act(), which receives observations.
    env = make_env(robot, "even")
    try:
        observation, _ = env.reset(seed=SEED)
        policy = _new_policy(
            observation,
            env.action_space.shape[0],
            parameters,
        )
        initial_x = float(env.unwrapped.data.qpos[0])
        last_x = initial_x
        total_reward = 0.0
        total_action_effort = 0.0
        total_steps = 0
        last_action = np.zeros(env.action_space.shape, dtype=np.float32)
        episode_ended = False

        print(f"\nStarting live {robot.title()} ESN visualization. "
              "Close the MuJoCo window to stop.")
        print(f"Stages are cumulative step milestones: {VISUAL_TEST_STEPS}")

        with mujoco.viewer.launch_passive(
            env.unwrapped.model,
            env.unwrapped.data,
        ) as viewer:
            for milestone in VISUAL_TEST_STEPS:
                while total_steps < milestone and viewer.is_running():
                    # The action is derived only from the robot observation.
                    last_action = np.clip(
                        policy.act(observation),
                        env.action_space.low,
                        env.action_space.high,
                    )
                    observation, reward, terminated, truncated, _ = env.step(
                        last_action
                    )
                    total_reward += float(reward)
                    total_action_effort += float(
                        np.mean(np.square(last_action))
                    )
                    total_steps += 1
                    last_x = float(env.unwrapped.data.qpos[0])
                    viewer.sync()
                    time.sleep(VIEWER_POLL_SECONDS)

                    if terminated or truncated:
                        # Stop at the episode boundary so the baseline
                        # displacement remains from one seeded rollout.
                        episode_ended = True
                        break

                if not viewer.is_running():
                    print("Viewer closed; stopping the remaining stages.")
                    break

                mean_effort = total_action_effort / total_steps
                print(
                    f"Stage target {milestone}, reached {total_steps} steps: "
                    f"reward={total_reward:.6g}, "
                    f"current-episode displacement={last_x - initial_x:.6g} m, "
                    f"mean squared action={mean_effort:.6g}, "
                    f"terminated={episode_ended}"
                )
                print("  latest motor command: "
                      f"{np.array2string(last_action, precision=3)}")
                if episode_ended:
                    print("Episode ended; remaining longer stages were skipped.")
                    break

    finally:
        env.close()


def main() -> None:
    """Compare Ant reservoir sizes, then visualize the largest one."""
    print("Ant baseline displacement comparison; same even scene and seed "
          "for every reservoir size.")
    results = []
    for reservoir_size in ANT_VISUAL_RESERVOIR_SIZES:
        print(f"\nOptimizing Ant readout with {reservoir_size} reservoir units...")
        parameters, training_record = _train_ant_for_displacement(
            SEED,
            reservoir_size,
        )
        results.append((parameters, training_record))

    baseline_displacement = results[0][1]["train_displacement"]
    print("\nAnt best baseline displacement by reservoir size")
    for _, training_record in results:
        displacement = training_record["train_displacement"]
        change = displacement - baseline_displacement
        print(
            f"  {training_record['reservoir_size']:>3} units: "
            f"{displacement:>9.4f} m "
            f"(change from {ANT_VISUAL_RESERVOIR_SIZES[0]} units: "
            f"{change:+.4f} m; "
            f"evaluations={training_record['train_evals']})"
        )

    parameters, training_record = results[-1]
    print("\nSelected largest-reservoir Ant configuration:")
    _print_best_configuration("ant", training_record)
    _visualize_stages("ant", parameters)


if __name__ == "__main__":
    main()
