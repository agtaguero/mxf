"""Resolve the portable RoboDojo robot configuration at the cuRobo API boundary."""

from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch


@contextmanager
def planner_paths(source):
    from env.planner_manager.curobo_planner import CuroboPlanner

    original = CuroboPlanner._build_robot_and_scene_cfg

    def build(planner, config, table_height):
        config = deepcopy(config)
        kinematics = config["robot_cfg"]["kinematics"]
        for name in ("asset_root_path", "urdf_path", "collision_spheres"):
            value = kinematics.get(name)
            if isinstance(value, str) and value.startswith("./Assets/"):
                kinematics[name] = str((source / value).resolve(strict=True))
        return original(planner, config, table_height)

    with patch.object(CuroboPlanner, "_build_robot_and_scene_cfg", build):
        yield
