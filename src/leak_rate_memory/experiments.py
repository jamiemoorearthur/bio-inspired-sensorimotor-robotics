"""Train ESN readouts, then record the automatic four-environment demo.

System flow
===========
1. Read fixed experiment settings from config.py and seed the random sources.
2. Search a trainable ESN output/readout matrix on the even baseline for each
   robot. The environment supplies observations to the policy; the policy
   receives no environment name or terrain label.
3. Reuse each trained readout to record the same robot in each configured
   scene. Each standalone clip starts a fresh reservoir state.
4. Record one additional Ant clip that rebuilds the scene between conditions
   while preserving the Ant policy's reservoir state.
5. Write training metrics and video manifests beside the videos.

The detailed algorithm parameters live in config.py; this file explains where
each setting enters the experiment and how the data flows between components.
"""
from __future__ import annotations

import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

from config import (
    DEMO_ENVIRONMENTS,
    DEMO_EPISODE_STEPS,
    DEMO_PROGRESS_WEIGHT,
    DEMO_CONTROL_COST,
    DEMO_ACTION_BONUS,
    DEMO_TRAIN_GENERATIONS,
    DEMO_TRAIN_POPULATION,
    DEMO_TRAIN_EPISODES,
    DEMO_STEPS_PER_ENVIRONMENT,
    DEMO_SWITCH_SEED_OFFSET,
    ELITE_COUNT,
    ESN_RESERVOIR_SIZE,
    INITIAL_STD,
    MIN_STD,
    OPTIMIZER_DECAY,
    SEED,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_LEAK_RATE,
    VIDEO_MEMORY_RATE,
    VIDEO_OUT,
    VIDEO_RUN_ID_FORMAT,
    VIDEO_WIDTH,
    VIEWER_POLL_SECONDS,
)
from envs import make_env
from leaky_esn import LeakyESN


def _video_run_directory() -> Path:
    """Create a unique timestamped run without touching existing videos."""
    # A UTC timestamp gives each batch its own folder, so output files from a
    # previous run are not replaced. VIDEO_RUN_ID_FORMAT controls the name.
    run_id = datetime.now(timezone.utc).strftime(VIDEO_RUN_ID_FORMAT)
    output = VIDEO_OUT / f"automatic_batch_{run_id}"
    # The videos directory may not exist in a fresh checkout. Create its
    # parents before allocating this unique run folder.
    output.mkdir(parents=True, exist_ok=False)
    for robot in ("ant", "swimmer"):
        (output / robot).mkdir()
    return output


def _new_policy(observation: np.ndarray, action_dim: int,
                parameters: np.ndarray,
                reservoir_size: int = ESN_RESERVOIR_SIZE) -> LeakyESN:
    # ESN_RESERVOIR_SIZE, ESN_SPECTRAL_RADIUS, and ESN_INPUT_SCALE are applied
    # inside LeakyESN. VIDEO_LEAK_RATE controls reservoir state update speed;
    # VIDEO_MEMORY_RATE scales recurrent feedback from the previous state.
    # The reservoir matrices are generated from SEED and stay fixed. The
    # supplied parameters are the trainable action readout only.
    policy = LeakyESN(
        observation.size,
        action_dim,
        VIDEO_LEAK_RATE,
        VIDEO_MEMORY_RATE,
        SEED,
        reservoir_size,
    )
    policy.set_parameters(parameters)
    policy.reset()
    return policy


def _append_frame(renderer: mujoco.Renderer, data: mujoco.MjData,
                  writer) -> None:
    # Render the current simulator state and append one RGB frame to the MP4.
    renderer.update_scene(data)
    writer.append_data(renderer.render())


def _record_environment(robot: str, environment: str,
                        parameters: np.ndarray, output: Path,
                        manual_recording: bool = False) -> dict:
    """Record one ESN episode; its only policy input is the observation."""
    # The environment label is used here only to construct the physics scene.
    # It is not passed to policy.act(); that method receives observation alone.
    env = make_env(robot, environment)
    try:
        # Reset simulator randomness with the fixed seed for a reproducible
        # initial state. reset() also provides the policy's observation vector.
        observation, _ = env.reset(seed=SEED)
        policy = _new_policy(
            observation,
            env.action_space.shape[0],
            parameters,
        )
        filename = f"{robot}_{environment}_esn_seed{SEED}.mp4"
        video_path = output / robot / filename
        completed_steps = 0
        # VIDEO_FPS sets playback frame rate; VIDEO_WIDTH/HEIGHT set render
        # resolution. The loop is capped by DEMO_STEPS_PER_ENVIRONMENT and can
        # also end on simulator termination, time limit, or viewer closure.
        with imageio.get_writer(video_path, fps=VIDEO_FPS) as writer:
            renderer = mujoco.Renderer(
                env.unwrapped.model,
                height=VIDEO_HEIGHT,
                width=VIDEO_WIDTH,
            )
            recording = {"started": not manual_recording,
                         "stopped": False}

            if manual_recording:
                def key_callback(key: int) -> None:
                    if key in (ord("r"), ord("R")):
                        recording["started"] = True
                        print("Recording started (R)")
                    elif key == ord(" "):
                        recording["stopped"] = True
                        print("Recording stopped (Space)")

                viewer = mujoco.viewer.launch_passive(
                    env.unwrapped.model,
                    env.unwrapped.data,
                    key_callback=key_callback,
                )
            else:
                viewer = mujoco.viewer.launch_passive(
                    env.unwrapped.model,
                    env.unwrapped.data,
                )
            try:
                if manual_recording:
                    print("Press R to start recording.")
                    while viewer.is_running():
                        viewer.sync()
                        if recording["started"]:
                            break
                        time.sleep(VIEWER_POLL_SECONDS)
                    if recording["started"]:
                        _append_frame(renderer, env.unwrapped.data, writer)

                for _ in range(DEMO_STEPS_PER_ENVIRONMENT):
                    if not viewer.is_running():
                        break
                    if manual_recording and not recording["started"]:
                        break
                    if manual_recording and recording["stopped"]:
                        break
                    # The policy maps the current observation to joint
                    # commands. Clipping enforces the robot's actuator limits.
                    action = np.clip(
                        policy.act(observation),
                        env.action_space.low,
                        env.action_space.high,
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    completed_steps += 1
                    _append_frame(renderer, env.unwrapped.data, writer)
                    viewer.sync()
                    if terminated or truncated:
                        break
                    # Give the GUI time to refresh between simulation steps.
                    time.sleep(VIEWER_POLL_SECONDS)
            finally:
                viewer.close()
                renderer.close()
        return {
            "robot": robot,
            "environment": environment,
            "controller": "esn",
            "leak_rate": VIDEO_LEAK_RATE,
            "memory_rate": VIDEO_MEMORY_RATE,
            "seed": SEED,
            "steps": completed_steps,
            "video": str(video_path.relative_to(VIDEO_OUT)),
        }
    finally:
        env.close()


def _evaluate_demo_candidate(robot: str, parameters: np.ndarray,
                             seed: int,
                             reservoir_size: int = ESN_RESERVOIR_SIZE
                             ) -> tuple[float, float, float]:
    """Score sensor-only locomotion on the robot's baseline scene.

    Reward shaping adds measured forward displacement to the simulator reward
    and penalizes large motor commands. The shaping signal is used only for
    training; it is never supplied to the controller.
    """
    # Training occurs on the even baseline for both robots. The duplicated
    # conditional currently resolves to "even" in either case.
    baseline = "even" if robot == "ant" else "even"
    env = make_env(robot, baseline)
    try:
        observation, _ = env.reset(seed=seed)
        policy = _new_policy(
            observation,
            env.action_space.shape[0],
            parameters,
            reservoir_size,
        )
        initial_x = float(env.unwrapped.data.qpos[0])
        previous_x = initial_x
        total_reward = 0.0
        total_effort = 0.0
        # This is a training-only objective. Simulator reward measures the
        # environment's task reward; weighted x-progress favors forward travel;
        # action effort measures squared motor-command magnitude.
        for _ in range(DEMO_EPISODE_STEPS):
            action = np.clip(
                policy.act(observation),
                env.action_space.low,
                env.action_space.high,
            )
            observation, reward, terminated, truncated, _ = env.step(action)
            position_x = float(env.unwrapped.data.qpos[0])
            total_reward += float(reward)
            total_reward += DEMO_PROGRESS_WEIGHT * (position_x - previous_x)
            total_effort += float(np.mean(np.square(action)))
            previous_x = position_x
            if terminated or truncated:
                break
        displacement = float(env.unwrapped.data.qpos[0]) - initial_x
        # Current implementation adds progress at every step above and adds
        # the full displacement again below. Preserve this behavior for now;
        # DEMO_PROGRESS_WEIGHT is the coefficient for both progress terms.
        # The effort average divides by the configured episode cap, even if the
        # episode ended early. The positive action bonus and control cost are
        # both applied to the accumulated mean/sum action magnitudes below.
        mean_squared_action = total_effort / DEMO_EPISODE_STEPS
        score = (
            total_reward
            + DEMO_PROGRESS_WEIGHT * displacement
            + DEMO_ACTION_BONUS * mean_squared_action
            - DEMO_CONTROL_COST * total_effort
        )
        return score, displacement, total_effort
    finally:
        env.close()


def _train_demo_policy(robot: str, seed: int) -> tuple[np.ndarray, dict]:
    """Search ESN readouts for a repeatable, visibly moving baseline gait."""
    # Determine the readout parameter count: one weight per reservoir unit for
    # each actuator. The policy's observation and action sizes come from the
    # selected robot's Gymnasium spaces.
    env = make_env(robot, "even")
    try:
        observation, _ = env.reset(seed=seed)
        action_dim = env.action_space.shape[0]
        dimension = action_dim * ESN_RESERVOIR_SIZE
    finally:
        env.close()

    rng = np.random.default_rng(seed)
    mean = np.zeros(dimension, dtype=np.float32)
    std = np.full(dimension, INITIAL_STD, dtype=np.float32)
    best_parameters = mean.copy()
    best_score = -np.inf
    best_displacement = 0.0
    best_effort = 0.0
    evaluations = 0
    # This is a small population-based search (a cross-entropy style update).
    # DEMO_TRAIN_POPULATION candidates are evaluated each generation, giving
    # DEMO_TRAIN_EPISODES total evaluations. One candidate carries the current
    # mean; the others are Gaussian samples controlled by INITIAL_STD.
    for _ in range(DEMO_TRAIN_GENERATIONS):
        population = [mean.copy()]
        population.extend(
            mean + std * rng.normal(size=dimension)
            for _ in range(DEMO_TRAIN_POPULATION - 1)
        )
        scored = []
        for candidate in population:
            score, displacement, effort = _evaluate_demo_candidate(
                robot, candidate, seed
            )
            evaluations += 1
            scored.append((score, displacement, effort, candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        # Keep the best candidate seen so far. The next generation's mean is
        # the average of the ELITE_COUNT best readouts; OPTIMIZER_DECAY shrinks
        # the search spread while MIN_STD prevents it collapsing to zero.
        if scored[0][0] > best_score:
            best_score, best_displacement, best_effort, best_parameters = (
                scored[0][0], scored[0][1], scored[0][2], scored[0][3].copy()
            )
        mean = np.mean([item[3] for item in scored[:ELITE_COUNT]], axis=0)
        std = np.maximum(std * OPTIMIZER_DECAY, MIN_STD)
    if evaluations != DEMO_TRAIN_EPISODES:
        raise ValueError("Demo training budget constants are inconsistent")
    # train_reward is the shaped objective returned by the scorer, not raw
    # simulator reward. train_displacement and mean_squared_action are separate
    # diagnostic values for the selected candidate.
    return best_parameters, {
        "robot": robot,
        "controller": "esn",
        "training_condition": "even",
        "seed": seed,
        "train_evals": evaluations,
        "train_reward": float(best_score),
        "train_displacement": float(best_displacement),
        "mean_squared_action": float(best_effort / DEMO_EPISODE_STEPS),
        "objective": "simulator reward plus weighted forward displacement and motor activity bonus, minus action effort",
    }


def _record_ant_environment_switch(parameters: np.ndarray,
                                   output: Path,
                                   manual_recording: bool = False) -> dict:
    """Automatically cycle one Ant ESN through all four scenes in one clip."""
    # The physics environment is recreated for each condition. Unlike each
    # standalone clip, the ESN object is deliberately retained, so its internal
    # reservoir state carries across scene transitions. Observations still
    # provide the only policy input; labels are used only by make_env/logging.
    policy = None
    total_steps = 0
    transitions = []
    video_path = output / "ant" / f"ant_esn_auto_switch_seed{SEED}.mp4"
    recording = {"started": not manual_recording,
                 "stopped": False}

    if manual_recording:
        def key_callback(key: int) -> None:
            if key in (ord("r"), ord("R")):
                recording["started"] = True
                print("Recording started (R)")
            elif key == ord(" "):
                recording["stopped"] = True
                print("Recording stopped (Space)")
    else:
        key_callback = None

    with imageio.get_writer(video_path, fps=VIDEO_FPS) as writer:
        for index, environment in enumerate(DEMO_ENVIRONMENTS):
            env = make_env("ant", environment)
            renderer = None
            viewer = None
            try:
                # Offset the seed by scene index to make each scene reset
                # deterministic while using distinct simulator reset streams.
                observation, _ = env.reset(
                    seed=SEED + index * DEMO_SWITCH_SEED_OFFSET
                )
                if policy is None:
                    policy = _new_policy(
                        observation,
                        env.action_space.shape[0],
                        parameters,
                    )
                renderer = mujoco.Renderer(
                    env.unwrapped.model,
                    height=VIDEO_HEIGHT,
                    width=VIDEO_WIDTH,
                )
                if manual_recording:
                    viewer = mujoco.viewer.launch_passive(
                        env.unwrapped.model,
                        env.unwrapped.data,
                        key_callback=key_callback,
                    )
                else:
                    viewer = mujoco.viewer.launch_passive(
                        env.unwrapped.model,
                        env.unwrapped.data,
                    )
                if not manual_recording or recording["started"]:
                    _append_frame(renderer, env.unwrapped.data, writer)
                elif not recording["stopped"]:
                    print("Press R to start recording.")
                    while viewer.is_running():
                        viewer.sync()
                        if recording["started"]:
                            _append_frame(
                                renderer, env.unwrapped.data, writer
                            )
                            break
                        time.sleep(VIEWER_POLL_SECONDS)
                transitions.append({
                    "environment": environment,
                    "step": total_steps,
                })
                for _ in range(DEMO_STEPS_PER_ENVIRONMENT):
                    if not viewer.is_running():
                        break
                    if manual_recording and (
                        not recording["started"] or recording["stopped"]
                    ):
                        break
                    # Reuse the same policy/readout and its carried state; the
                    # current scene's observation determines each action.
                    action = np.clip(
                        policy.act(observation),
                        env.action_space.low,
                        env.action_space.high,
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    total_steps += 1
                    _append_frame(renderer, env.unwrapped.data, writer)
                    viewer.sync()
                    if terminated or truncated:
                        break
                    time.sleep(VIEWER_POLL_SECONDS)
                if manual_recording and recording["stopped"]:
                    break
            finally:
                if viewer is not None:
                    viewer.close()
                if renderer is not None:
                    renderer.close()
                env.close()

    return {
        "robot": "ant",
        "environment": "automatic_cycle",
        "controller": "esn",
        "leak_rate": VIDEO_LEAK_RATE,
        "memory_rate": VIDEO_MEMORY_RATE,
        "seed": SEED,
        "steps": total_steps,
        "transitions": transitions,
        "video": str(video_path.relative_to(VIDEO_OUT)),
    }


def _write_run_files(output: Path, training: list[dict],
                     records: list[dict]) -> None:
    # JSON keeps full training/transition records. CSV is a compact index of
    # the clips and their robot, environment, controller, and seed metadata.
    with (output / "training.json").open("w", encoding="utf-8") as stream:
        json.dump({"records": training}, stream, indent=2)
    with (output / "video_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump({
            "seed": SEED,
            "environments": list(DEMO_ENVIRONMENTS),
            "policy_inputs": "robot observations only",
            "records": records,
        }, stream, indent=2)
    with (output / "video_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = (
            "robot", "environment", "controller", "leak_rate",
            "memory_rate", "seed", "steps", "video",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {key: record.get(key, "") for key in fields}
            for record in records
        )


def main() -> None:
    # STEP 1 — Fix Python and NumPy random streams before generating policies
    # or candidates. Simulation resets receive explicit seeds at each episode.
    random.seed(SEED)
    np.random.seed(SEED)

    # STEP 2 — Allocate a fresh output directory for this run.
    output = _video_run_directory()

    training = []
    parameters_by_robot = {}
    for robot in ("ant", "swimmer"):
        # STEP 3 — Train one readout per robot on the even baseline. Leak and
        # memory rates are fixed video configuration values, not searched here.
        print(f"Training a locomoting {robot} ESN on the even baseline...")
        parameters, training_record = _train_demo_policy(robot, SEED)
        parameters_by_robot[robot] = parameters
        training_record.update({
            "leak_rate": VIDEO_LEAK_RATE,
            "memory_rate": VIDEO_MEMORY_RATE,
        })
        training.append(training_record)
        print(
            f"Finished {robot}: train_evals={training_record['train_evals']}, "
            f"displacement={training_record['train_displacement']:.4g}, "
            f"reward={training_record['train_reward']:.6g}"
        )

    records = []
    # STEP 4 — Record four standalone conditions for each robot. Together
    # these loops produce eight condition clips; each gets a reset policy.
    for robot in ("ant", "swimmer"):
        for environment in DEMO_ENVIRONMENTS:
            print(f"Recording {robot} in {environment}...")
            record = _record_environment(
                robot,
                environment,
                parameters_by_robot[robot],
                output,
                manual_recording=True,
            )
            records.append(record)
            print(f"Saved {record['video']}")

    # STEP 5 — Record the ninth clip: one Ant policy across the ordered scenes.
    print("Recording automatic Ant environment changes...")
    switch_record = _record_ant_environment_switch(
        parameters_by_robot["ant"],
        output,
        manual_recording=True,
    )
    records.append(switch_record)
    print(f"Saved {switch_record['video']}")

    # STEP 6 — Save machine-readable run records after all videos complete.
    _write_run_files(output, training, records)
    print(f"Completed automatic 9-video batch: {output}")


if __name__ == "__main__":
    main()
