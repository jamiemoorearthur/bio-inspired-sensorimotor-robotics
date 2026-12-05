"""Train on permitted baselines and evaluate frozen policies across conditions."""
import csv
import json
import numpy as np
from config import (CONDITIONS, ELITE_COUNT, GENERATIONS, INITIAL_STD,
                   MAX_STEPS, MIN_STD, OUT, POPULATION, SEED, TEST_EVALS,
                   TRAIN_EVALS, ESN_RESERVOIR_SIZE, ESN_SPECTRAL_RADIUS,
                   ESN_INPUT_SCALE, LEAK_RATES, MEMORY_RATES,
                   CPG_PARAMETER_COUNT, OPTIMIZER_DECAY, EVAL_SEED_OFFSET)
from envs import make_env
from leaky_esn import LeakyESN
from cpg_policy import CPGPolicy


def evaluate(robot, condition, level, kind, params, seed, leak, memory):
    env = make_env(robot, condition, level)
    obs, _ = env.reset(seed=seed)
    if kind == "esn":
        policy = LeakyESN(obs.size, env.action_space.shape[0], leak, memory, SEED)
    else:
        policy = CPGPolicy(env.action_space.shape[0], SEED)
    policy.set_parameters(params)
    policy.reset()
    total = 0.0
    for _ in range(MAX_STEPS):
        action = np.clip(policy.act(obs), env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    env.close()
    return total


def train(robot, kind, leak, memory, rng):
    condition, level = ("flat", 0.0) if robot == "ant" else ("low", 1.0)
    env = make_env(robot, condition, level)
    obs, _ = env.reset(seed=SEED)
    dim = (env.action_space.shape[0] * ESN_RESERVOIR_SIZE
           if kind == "esn" else env.action_space.shape[0] * CPG_PARAMETER_COUNT)
    env.close()
    mean = np.zeros(dim)
    std = np.full(dim, INITIAL_STD)
    best_score, best = -np.inf, mean.copy()
    evaluations = 0
    for generation in range(GENERATIONS):
        candidates = [mean.copy()]
        candidates.extend(mean + std * rng.normal(size=dim)
                          for _ in range(POPULATION - 1))
        scored = []
        for candidate in candidates:
            score = evaluate(robot, condition, level, kind, candidate, SEED,
                             leak, memory)
            evaluations += 1
            scored.append((score, candidate))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if scored[0][0] > best_score:
            best_score, best = scored[0][0], scored[0][1].copy()
        mean = np.mean([item[1] for item in scored[:ELITE_COUNT]], axis=0)
        std = np.maximum(std * OPTIMIZER_DECAY, MIN_STD)
    if evaluations != TRAIN_EVALS:
        raise ValueError("TRAIN_EVALS must equal POPULATION * GENERATIONS")
    return best, best_score, evaluations


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    training = []
    for robot in ("ant", "swimmer"):
        for leak in LEAK_RATES:
            for memory in MEMORY_RATES:
                for kind in ("cpg", "esn"):
                    params, score, budget = train(robot, kind, leak, memory, rng)
                    training.append({"robot": robot,
                                     "train_condition": condition,
                                     "train_level": level,
                                     "controller": kind,
                                     "leak_rate": leak, "memory_rate": memory,
                                     "train_reward": score, "train_evals": budget})
                    for test_robot, condition, level in CONDITIONS:
                        if test_robot != robot or (robot == "ant" and condition == "flat") or (robot == "swimmer" and condition == "low"):
                            continue
                        for repetition in range(TEST_EVALS):
                            seed = SEED + EVAL_SEED_OFFSET + repetition
                            reward = evaluate(robot, condition, level, kind,
                                              params, seed, leak, memory)
                            rows.append({"robot": robot, "condition": condition,
                                         "level": level, "controller": kind,
                                         "leak_rate": leak, "memory_rate": memory,
                                         "seed": seed, "reward": reward})
    with (OUT / "training.json").open("w", encoding="utf-8") as f:
        json.dump({"train_evals_per_controller": TRAIN_EVALS,
                   "records": training}, f, indent=2)
    with (OUT / "evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
