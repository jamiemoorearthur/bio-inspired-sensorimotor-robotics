"""Create stock robot environments with test-only physical variations."""
import gymnasium as gym
import numpy as np


def make_env(robot, condition, level):
    # Condition labels are consumed here only, never passed to a controller.
    env = gym.make("Ant-v5" if robot == "ant" else "Swimmer-v5")
    if robot == "ant" and condition != "flat":
        model = env.unwrapped.model
        # The stock Ant floor is geom 0. The physical model carries the
        # condition; neither its label nor its level leaves this factory.
        if condition == "slope":
            env.unwrapped.model.geom_quat[0] = (np.cos(level / 2), 0,
                                                np.sin(level / 2), 0)
        elif condition == "rough":
            env.unwrapped.model.geom_friction[:, 0] *= 1.0 + level
    if robot == "swimmer":
        env.unwrapped.model.opt.viscosity *= level
    return env
