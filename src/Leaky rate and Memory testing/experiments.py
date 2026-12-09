"""Train and record keypad-selected CPG/ESN demonstrations in MuJoCo."""
from __future__ import annotations
import csv
import json
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import glfw
import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

from config import (
    KEYPAD_FIRST_KEY,
    KEYPAD_LAST_KEY,
    MAX_STEPS,
    OUT,
    SEED,
    VIDEO_CONDITIONS,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_LEAK_RATE,
    VIDEO_MEMORY_RATE,
    VIDEO_WIDTH,
    VIEWER_POLL_SECONDS,
)
from cpg_policy import CPGPolicy
from envs import make_env
from leaky_esn import LeakyESN
from run import train


def _video_run_directory() -> Path:
    """Create a fresh run directory so existing videos are never overwritten."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = OUT / "videos" / f"keypad_batch_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def _key_index(key: int) -> int | None:
    """Translate keypad 1-4 to zero-based condition index."""
    if KEYPAD_FIRST_KEY <= key <= KEYPAD_LAST_KEY:
        return key - KEYPAD_FIRST_KEY
    return None


def _new_policy(kind: str, observation: np.ndarray, action_dim: int,
                parameters: np.ndarray):
    if kind == "esn":
        policy = LeakyESN(
            observation.size, action_dim, VIDEO_LEAK_RATE,
            VIDEO_MEMORY_RATE, SEED,
        )
    else:
        policy = CPGPolicy(action_dim, SEED)
    policy.set_parameters(parameters)
    policy.reset()
    return policy


def _append_frame(renderer: mujoco.Renderer, data: mujoco.MjData,
                  writer) -> None:
    renderer.update_scene(data)
    writer.append_data(renderer.render())


def _record_episode(robot: str, condition_index: int, kind: str,
                    parameters: np.ndarray, output: Path) -> dict:
    """Record one seeded policy episode; only observations enter the policy."""
    condition, level, label = VIDEO_CONDITIONS[robot][condition_index]
    env = make_env(robot, condition, level)
    try:
        observation, _ = env.reset(seed=SEED)
        policy = _new_policy(
            kind, observation, env.action_space.shape[0], parameters
        )
        filename = (
            f"{robot}_key{condition_index + 1}_{kind}_seed{SEED}.mp4"
        )
        video_path = output / filename
        with imageio.get_writer(video_path, fps=VIDEO_FPS) as writer:
            renderer = mujoco.Renderer(
                env.unwrapped.model, height=VIDEO_HEIGHT, width=VIDEO_WIDTH
            )
            viewer = mujoco.viewer.launch_passive(
                env.unwrapped.model, env.unwrapped.data
            )
            try:
                completed_steps = 0
                _append_frame(renderer, env.unwrapped.data, writer)
                for _ in range(MAX_STEPS):
                    if not viewer.is_running():
                        break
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
                    time.sleep(VIEWER_POLL_SECONDS)
            finally:
                viewer.close()
                renderer.close()
        return {
            "robot": robot,
            "keypad": condition_index + 1,
            "condition": condition,
            "level": level,
            "condition_label": label,
            "controller": kind,
            "seed": SEED,
            "steps": completed_steps,
            "video": str(video_path.relative_to(OUT)),
        }
    finally:
        env.close()


def _wait_for_key(robot: str, seen: set[int]) -> int:
    """Keep a MuJoCo window open until a not-yet-used keypad slot is chosen."""
    condition, level, _ = VIDEO_CONDITIONS[robot][0]
    env = make_env(robot, condition, level)
    selected: list[int] = []
    lock = threading.Lock()

    def key_callback(key: int) -> None:
        index = _key_index(key)
        if index is not None:
            with lock:
                selected.append(index)

    try:
        env.reset(seed=SEED)
        viewer = mujoco.viewer.launch_passive(
            env.unwrapped.model,
            env.unwrapped.data,
            key_callback=key_callback,
        )
        try:
            print(
                f"{robot}: press keypad 1-4 to select the next condition. "
                "Each unused key records one CPG and one ESN video."
            )
            while viewer.is_running():
                with lock:
                    choice = selected.pop(0) if selected else None
                if choice is not None:
                    if choice in seen:
                        print("That slot is already recorded; select a missing key.")
                    else:
                        return choice
                viewer.sync()
                time.sleep(VIEWER_POLL_SECONDS)
        finally:
            viewer.close()
    finally:
        env.close()
    raise RuntimeError("MuJoCo viewer closed before a condition was selected.")


def _switching_ant_esn(parameters: np.ndarray, output: Path) -> list[dict]:
    """Record one Ant ESN clip while keypad presses change the physical model."""
    transitions: list[dict] = []
    condition_index = 0
    observation = None
    env = None
    viewer = None
    renderer = None
    callback_queue: list[int] = []
    callback_lock = threading.Lock()

    def key_callback(key: int) -> None:
        index = _key_index(key)
        if index is not None:
            with callback_lock:
                callback_queue.append(index)

    def open_condition(index: int, reset_seed: int):
        selected_condition, selected_level, selected_label = (
            VIDEO_CONDITIONS["ant"][index]
        )
        selected_env = make_env("ant", selected_condition, selected_level)
        selected_obs, _ = selected_env.reset(seed=reset_seed)
        selected_renderer = mujoco.Renderer(
            selected_env.unwrapped.model,
            height=VIDEO_HEIGHT,
            width=VIDEO_WIDTH,
        )
        selected_viewer = mujoco.viewer.launch_passive(
            selected_env.unwrapped.model,
            selected_env.unwrapped.data,
            key_callback=key_callback,
        )
        return (selected_env, selected_obs, selected_renderer, selected_viewer,
                selected_label, selected_condition, selected_level)

    try:
        condition, level, _ = VIDEO_CONDITIONS["ant"][condition_index]
        env = make_env("ant", condition, level)
        observation, _ = env.reset(seed=SEED)
        policy = _new_policy(
            "esn", observation, env.action_space.shape[0], parameters
        )
        env.close()
        env, observation, renderer, viewer, label, condition, level = (
            open_condition(condition_index, SEED)
        )
        video_path = output / f"ant_esn_behavior_change_seed{SEED}.mp4"
        with imageio.get_writer(video_path, fps=VIDEO_FPS) as writer:
            total_steps = 0
            switch_count = 0
            _append_frame(renderer, env.unwrapped.data, writer)
            print(
                "Ant ESN behavior-change clip: press keypad 1-4 during the "
                "rollout to change the physical condition. The ESN receives "
                "only the new robot observation."
            )
            while viewer.is_running() and total_steps < MAX_STEPS:
                with callback_lock:
                    next_index = callback_queue.pop(0) if callback_queue else None
                if next_index is not None and next_index != condition_index:
                    viewer.close()
                    renderer.close()
                    env.close()
                    condition_index = next_index
                    switch_count += 1
                    next_seed = SEED + switch_count
                    env, observation, renderer, viewer, label, condition, level = (
                        open_condition(condition_index, next_seed)
                    )
                    policy.reset()
                    transitions.append({
                        "keypad": condition_index + 1,
                        "condition": condition,
                        "level": level,
                        "condition_label": label,
                        "seed": next_seed,
                    })
                    _append_frame(renderer, env.unwrapped.data, writer)
                    continue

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
                    if not switch_count:
                        observation, _ = env.reset(seed=SEED + total_steps)
                        policy.reset()
                    else:
                        break
                time.sleep(VIEWER_POLL_SECONDS)
        if not switch_count:
            raise RuntimeError(
                "No keypad environment change was recorded in the Ant ESN clip."
            )
        return [{
            "robot": "ant",
            "controller": "esn",
            "seed": SEED,
            "steps": total_steps,
            "video": str(video_path.relative_to(OUT)),
            "transitions": transitions,
        }]
    finally:
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()
        if env is not None:
            env.close()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    output = _video_run_directory()
    manifest = {
        "seed": SEED,
        "training_budget_per_robot_controller": 0,
        "selected_leak_rate": VIDEO_LEAK_RATE,
        "selected_memory_rate": VIDEO_MEMORY_RATE,
        "condition_slots": {
            robot: [
                {"keypad": index + 1, "condition": condition,
                 "level": level, "label": label}
                for index, (condition, level, label)
                in enumerate(VIDEO_CONDITIONS[robot])
            ]
            for robot in VIDEO_CONDITIONS
        },
        "records": [],
    }

    trained: dict[str, dict[str, np.ndarray]] = {}
    training_records = []
    for robot in ("ant", "swimmer"):
        trained[robot] = {}
        for kind in ("cpg", "esn"):
            parameters, score, budget = train(
                robot, kind, VIDEO_LEAK_RATE, VIDEO_MEMORY_RATE
            )
            trained[robot][kind] = parameters
            training_records.append({
                "robot": robot,
                "controller": kind,
                "training_condition": "flat" if robot == "ant" else "low",
                "leak_rate": VIDEO_LEAK_RATE,
                "memory_rate": VIDEO_MEMORY_RATE,
                "train_reward": float(score),
                "train_evals": budget,
            })
            print(
                f"Trained {robot} {kind}: train_evals={budget}, "
                f"training reward={score:.6g}"
            )
    manifest["training_budget_per_robot_controller"] = training_records[0]["train_evals"]
    manifest["training"] = training_records

    for robot in ("ant", "swimmer"):
        selected_slots: set[int] = set()
        while len(selected_slots) < len(VIDEO_CONDITIONS[robot]):
            index = _wait_for_key(robot, selected_slots)
            selected_slots.add(index)
            for kind in ("cpg", "esn"):
                record = _record_episode(
                    robot, index, kind, trained[robot][kind], output
                )
                manifest["records"].append(record)
                print(f"Saved {record['video']}")

    manifest["records"].extend(
        _switching_ant_esn(trained["ant"]["esn"], output)
    )
    with (output / "video_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    with (output / "video_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        rows = [
            {key: value for key, value in record.items() if key != "transitions"}
            for record in manifest["records"]
        ]
        fields = list(rows[0]) if rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed video batch: {output}")


if __name__ == "__main__":
    main()
