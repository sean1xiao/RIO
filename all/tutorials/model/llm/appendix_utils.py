import torch

from pr2.envs.base_env import load_config
from pr2.envs.env import Env
from pr2.object.obj_cfg import UsdObjectConfig
from pr2.utils import DataPath


def add_objects_to_scene(scene: Env):
    apple1 = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(-0.41, 0.44, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    scene.add_obj_from_usd(apple1)

    apple2 = UsdObjectConfig(
        object_id="apple_02",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(-0.41, 0.38, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    scene.add_obj_from_usd(apple2)

    wine = UsdObjectConfig(
        object_id="wine_01",
        file_path="wine/wine.usd",
        semantic_label="wine",
        position=(-0.52, 0.35, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    scene.add_obj_from_usd(wine)

    milk = UsdObjectConfig(
        object_id="milk_01",
        file_path="milk/milk.usd",
        semantic_label="milk",
        position=(-0.52, 0.56, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    scene.add_obj_from_usd(milk)

    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(-1.20, -0.40, 0),
        orient=(1, 0, 0, 0),
        mass=0.01,
    )
    scene.add_obj_from_usd(table)


START_POSITION = torch.tensor([[-0.75, -0.3, 0.21]])
START_ORIENT = torch.tensor([[0.7011, 0, 0, 0.7011]])


def setup_exmaple_env():
    env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")
    env_cfg["scene"] = {"folder_name": "kitchen", "file_name": "kitchen.usd"}
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    robot_cfg["has_camera"] = True
    robot_cfg["resolution"] = (1344, 1344)
    env = Env(env_cfg)
    env.load_robot(robot_cfg)
    add_objects_to_scene(env)
    # Initialize the environment
    env.reset()
    # Get the robot and set its initial pose (position and orientation)
    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )

    for _ in range(10):  # Get camera ready, wait for initialization
        env.step()
    return env
