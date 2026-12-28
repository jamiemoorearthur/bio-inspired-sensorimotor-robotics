"""Create stock test environments and sensor-only automatic demo variants."""
from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from config import (
    DEMO_ENVIRONMENTS,
    SAND_FRICTION,
    SAND_RGBA,
    SWIMMER_EVEN_VISCOSITY,
    SWIMMER_CURRENT_DIRECTIONS,
    SWIMMER_CURRENT_FORCE,
    SWIMMER_CURRENT_PERIOD,
    SWIMMER_SAND_VISCOSITY,
    UNEVEN_TERRAIN_TILES,
    UNEVEN_TILE_FRICTION,
    UNEVEN_TILE_HALF_EXTENTS,
    UNEVEN_TILE_RGBA,
    WATER_DENSITY,
    WATER_SURFACE_HEIGHT,
    WATER_SURFACE_RGBA,
    WATER_SURFACE_SIZE,
    WATER_VISCOSITY,
)


def _asset_xml(robot: str) -> Path:
    asset_name = "ant.xml" if robot == "ant" else "swimmer.xml"
    return Path(gym.__file__).parent / "envs" / "mujoco" / "assets" / asset_name


def _numbers(values) -> str:
    return " ".join(str(value) for value in values)


def _add_water_surface(worldbody: ET.Element) -> None:
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "demo_water_surface",
            "type": "plane",
            "pos": f"0 0 {WATER_SURFACE_HEIGHT}",
            "size": _numbers(WATER_SURFACE_SIZE),
            "rgba": _numbers(WATER_SURFACE_RGBA),
            "contype": "0",
            "conaffinity": "0",
        },
    )


def _add_uneven_tiles(worldbody: ET.Element, visual_only: bool) -> None:
    for index, (x, y, center_z, half_height) in enumerate(UNEVEN_TERRAIN_TILES):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"demo_uneven_tile_{index}",
                "type": "box",
                "pos": _numbers((x, y, center_z)),
                "size": _numbers((*UNEVEN_TILE_HALF_EXTENTS, half_height)),
                "friction": _numbers(UNEVEN_TILE_FRICTION),
                "rgba": _numbers(UNEVEN_TILE_RGBA),
                "contype": "0" if visual_only else "1",
                "conaffinity": "0" if visual_only else "1",
                "condim": "3",
            },
        )


def _demo_model(robot: str, environment: str, temp_directory: Path) -> Path:
    """Write a temporary scene variant without editing Gymnasium's assets."""
    tree = ET.parse(_asset_xml(robot))
    root = tree.getroot()
    worldbody = root.find("worldbody")
    floor = next(
        geom for geom in worldbody.findall("geom")
        if geom.attrib.get("name") == "floor"
    )

    if environment == "uneven":
        _add_uneven_tiles(worldbody, visual_only=robot == "swimmer")
        if robot == "swimmer":
            root.find("option").set(
                "viscosity", str(SWIMMER_EVEN_VISCOSITY)
            )
    elif environment == "water":
        option = root.find("option")
        option.set("viscosity", str(WATER_VISCOSITY))
        if robot == "ant":
            option.set("density", str(WATER_DENSITY))
            for geom in worldbody.iter("geom"):
                if geom.attrib.get("name") != "floor":
                    geom.set("fluidshape", "ellipsoid")
        _add_water_surface(worldbody)
    elif environment == "sand":
        floor.set("friction", _numbers(SAND_FRICTION))
        floor.set("rgba", _numbers(SAND_RGBA))
        if robot == "swimmer":
            root.find("option").set("viscosity", str(SWIMMER_SAND_VISCOSITY))
    elif robot == "swimmer":
        root.find("option").set("viscosity", str(SWIMMER_EVEN_VISCOSITY))
        _add_water_surface(worldbody)

    if robot == "swimmer" and environment in ("uneven", "sand"):
        _add_water_surface(worldbody)

    model_path = temp_directory / f"{robot}_{environment}.xml"
    tree.write(model_path, encoding="utf-8", xml_declaration=True)
    return model_path


class _CurrentWrapper(gym.Wrapper):
    """Apply a fixed environmental current; the policy still sees observations only."""

    def __init__(self, env):
        super().__init__(env)
        self.body_id = mujoco.mj_name2id(
            self.unwrapped.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "torso",
        )
        self.step_index = 0

    def reset(self, **kwargs):
        self.step_index = 0
        self.unwrapped.data.xfrc_applied.fill(0)
        return self.env.reset(**kwargs)

    def step(self, action):
        directions = SWIMMER_CURRENT_DIRECTIONS
        phase = self.step_index % SWIMMER_CURRENT_PERIOD
        direction = directions[
            phase // (SWIMMER_CURRENT_PERIOD // len(directions))
        ]
        self.unwrapped.data.xfrc_applied.fill(0)
        self.unwrapped.data.xfrc_applied[self.body_id, 0] = (
            direction * SWIMMER_CURRENT_FORCE
        )
        self.step_index += 1
        return self.env.step(action)


def _make_demo_env(robot: str, environment: str):
    if robot not in ("ant", "swimmer"):
        raise ValueError(f"Unknown robot: {robot}")
    if environment not in DEMO_ENVIRONMENTS:
        raise ValueError(f"Unknown demo environment: {environment}")

    with tempfile.TemporaryDirectory(prefix="leaky_demo_scene_") as temporary:
        xml_path = _demo_model(robot, environment, Path(temporary))
        env = gym.make(
            "Ant-v5" if robot == "ant" else "Swimmer-v5",
            xml_file=str(xml_path),
        )

    if robot == "swimmer" and environment == "uneven":
        return _CurrentWrapper(env)
    return env


def make_env(robot, condition, level=None):
    """Create a stock benchmark condition or a named visual demo condition.

    Demo condition names are consumed only while the physical scene is built.
    The controller API receives observations and returns motor actions.
    """
    if condition in DEMO_ENVIRONMENTS:
        return _make_demo_env(robot, condition)

    env = gym.make("Ant-v5" if robot == "ant" else "Swimmer-v5")
    if robot == "ant" and condition != "flat":
        model = env.unwrapped.model
        if condition == "slope":
            model.geom_quat[0] = (np.cos(level / 2), 0, np.sin(level / 2), 0)
        elif condition == "rough":
            model.geom_friction[:, 0] *= 1.0 + level
    if robot == "swimmer":
        env.unwrapped.model.opt.viscosity *= level
    return env
