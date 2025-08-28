import json

import numpy as np
import torch
from matplotlib.pylab import default_rng

from pr2.envs import Env
from pr2.object import CubeConfig, UsdObjectConfig
from pr2.pathcfg import DataPath, load_config


def setup_cube_sorting_env(start_position: torch.tensor, start_orient: torch.tensor):
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")
    # Set up the environment to use the "pick_place" scene
    default_env_cfg["scene"]["folder_name"] = "pick_place"
    default_env_cfg["scene"]["file_name"] = "pick_place.usd"
    # Set the number of environments (robots) to 2
    default_env_cfg["env"]["num_robots"] = 2
    # Set seed to null to set up the environment randomly
    default_env_cfg["env"]["seed"] = None
    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    # Load robot with the configuration
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    robot_cfg.update({"has_camera": True, "resolution": (640, 480)})
    
    # 添加接触传感器
    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True
        
    env.load_robot(robot_cfg)

    # Add cube to the env
    colors = [
        np.array([1, 0, 0]),
        np.array([0, 0.18, -26]),
    ]  # ,blue: np.array([0, 0, 1])
    rng = default_rng()
    cube_color = colors[rng.choice([0, 1])]
    cube_pos_x = rng.choice([0.0, 0.44, -0.44])
    cube = CubeConfig(
        object_id="cube",
        semantic_label="cube",
        position=(cube_pos_x, -1.167, 0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor(cube_color),
    )
    env.add_cube(cube)
    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()
    # Get the robot and set its initial pose (position and orientation)
    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=start_position,
        orientations=start_orient,
    )
    # Adjust camera parameters for this task
    cameras = robots.get_camera()
    for robot_id in range(env.num_robots):
        cameras.set_local_pose(
            robot_id,
            np.array([0.1, 0.0, 0.001]),
            np.array([0.55, 0.444, -0.444, -0.55]),
            "usd",
        )
        cameras.set_focal_length(robot_id, 0.4)
        cameras.set_clipping_range(robot_id, 0.001, 1000000)

    for _ in range(10):  # wait for env initialize, get camera ready
        env.step()

    return env


def setup_food_preparation_env(
    controlled_robot_id: int,
    target_robot_id: int,
    start_position: torch.tensor,
    start_orient: torch.tensor,
):
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"
    default_env_cfg["scene"]["file_name"] = "kitchen.usd"

    # Set the number of environments (robots) to 2
    default_env_cfg["env"]["num_robots"] = 2

    # Set events
    default_env_cfg["events"] = {
        "LedEvent": {
            "controlled_robot_id": controlled_robot_id,
            "target_robot_id": target_robot_id,
            "threshold": 0.5,
        }
    }

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    # Load object to scene
    with open(
        f"{DataPath.scene}/kitchen/prepare_food_metadata.json", "r", encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    for obj in metadata:
        scale = obj.get("scale", None)
        usd_object = UsdObjectConfig(
            object_id=obj["object_id"],
            file_path=obj["file_path"],
            semantic_label=obj["semantic_label"],
            position=tuple(obj["position"]),
            orient=tuple(obj["orient"]),
            scale=scale,
        )
        env.add_obj_from_usd(usd_object)

    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_led", False):
        robot_cfg["has_led"] = True
    robot_cfg["has_camera"] = True
    robot_cfg["resolution"] = (1344, 1344)
    
    # 添加接触传感器
    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True

    env.load_robot(robot_cfg)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    # Get the robot and set its initial pose (position and orientation)
    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=start_position,
        orientations=start_orient,
    )

    for _ in range(10):  # wait for env initialized, get camera ready
        env.step()
    return env


def add_objects_to_cooperate_env(env):
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(-0.41, 0.44, 0.23),
        orient=(0.7071067690849304, 0, 0, 0.7071067690849304),
        mass=0.001,
    )

    wine = UsdObjectConfig(
        object_id="wine_01",
        file_path="wine/wine.usd",
        semantic_label="apple",
        position=(-0.52, 0.35, 0.23),
        orient=(0.7071067690849304, 0, 0, 0.7071067690849304),
        mass=0.001,
    )

    milk = UsdObjectConfig(
        object_id="milk_01",
        file_path="milk/milk.usd",
        semantic_label="milk",
        position=(-1.12, -0.46, 0.23),
        orient=(0.7071067690849304, 0, 0, 0.7071067690849304),
        mass=0.001,
    )

    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(-1.20, -0.40, 0),
        orient=(1, 0, 0, 0),
        mass=0.001,
    )
    env.add_obj_from_usd(apple)
    env.add_obj_from_usd(milk)
    env.add_obj_from_usd(table)
    env.add_obj_from_usd(wine)


def setup_cooperation_env(
    start_position: torch.tensor,
    start_orient: torch.tensor,
):
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"
    default_env_cfg["scene"]["file_name"] = "kitchen.usd"

    # Set the number of environments (robots) to 1
    default_env_cfg["env"]["num_robots"] = 1

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    # Load object to scene
    add_objects_to_cooperate_env(env)

    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_led", False):
        robot_cfg["has_led"] = True
    robot_cfg["has_camera"] = True
    robot_cfg["resolution"] = (1344, 1344)
    
    # 添加接触传感器
    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True

    env.load_robot(robot_cfg)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    # Get the robot and set its initial pose (position and orientation)
    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=start_position,
        orientations=start_orient,
    )

    for _ in range(10):  # wait for env initialized, get camera ready
        env.step()
    return env


def add_objects_to_challenge_env(env):
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(0.34, 0.56, 0.22),
        orient=(0.70241, 0.71177, 0, 0),
        mass=0.01,
    )

    plate = UsdObjectConfig(
        object_id="plate_01",
        file_path="dinner_ware/plate.usd",
        semantic_label="plate",
        position=(0.34, 0.55, 0.2),
        mass=0.01,
    )
    
    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(0.34, 0.6, 0),
        orient=(0.707, 0, 0, 0.707), 
        mass=0.01,
    )    
    bed = UsdObjectConfig(
        object_id="bed_01",
        file_path="bed/bed.usd",
        semantic_label="bed",
        position=(0.62, -1, 0),
        orient=(1, 0, 0, 50),
        mass=0.01,
    )
    cabinet = UsdObjectConfig(
        object_id="cabinet_01",
        file_path="cabinet/cabinet.usd",
        semantic_label="cabinet",
        position=(0.358, -1.1481, 0),
        orient=(0, 0, 0, 0.707),
        mass=0.01,
    )
    closet = UsdObjectConfig(
        object_id="closet_01",
        file_path="closet/closet.usd",
        semantic_label="closet",
        position=(0.0758, -0.7722, 0),
        orient=(0.707, 0, 0, 0.707), 
        mass=0.01,
    )
    sofa_2 = UsdObjectConfig(
        object_id="sofa_2_01",
        file_path="sofa/sofa_2.usd",
        semantic_label="sofa_2",
        position=(0.413, 1.029, 0),
        mass=0.01,
    )
    coffee_table_01 = UsdObjectConfig(
    object_id="coffee_table_01",
    file_path="table/coffee_table.usd",
    semantic_label="coffee_table",
    position=(-0.2739, 1.076, 0.00),
    mass=0.01,
    scale=(0.005, 0.005, 0.005)
     # 在x,y,z三个维度上都缩放1.5倍
    )   
    fridge = UsdObjectConfig(
        object_id="fridge_01",
        file_path="refrigerator/fridge.usd",
        semantic_label="fridge",
        position=(-0.642, -0.41812, 0),
        mass=0.01,
    )
    coffee_table_02 = UsdObjectConfig(
        object_id="coffee_table_02",
        file_path="table/coffee_table.usd",
        semantic_label="coffee_table",
        position=(0.47688, 0.07993, 0.00902),
        mass=0.01,
        scale=(0.004, 0.004, 0.004)
    )
    dining_chair = UsdObjectConfig(
        object_id="dining_chair_01",
        file_path="dining_chair/dining_chair.usd",
        semantic_label="dining_chair",
        position=(0.55644, 0.0738, 0),
        mass=0.01,
        orient=(0.707, 0, 0, 0.707),
    )
    coffee_machine = UsdObjectConfig(
        object_id="coffee_machine",
        file_path="coffee_machine/coffee_machine.usd",
        semantic_label="coffee_machine",
        position=(-0.27668, 1.15271, 0.15408),
        mass=0.01,
        orient=(0, 0, 0, 0.707),
    )    
    # 添加红色立方体（作为可移动物体）
    red_cube = CubeConfig(
        object_id="cube",
        semantic_label="cube",
        position=(-0.45, 0.82, 0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor(np.array([1, 0, 0])),  # 红色立方体
    )
    
    # 添加蓝色立方体（作为目标区域）
    blue_cube = CubeConfig(
        object_id="blue_target_cube",
        semantic_label="blue_section",  # 使用"blue_section"作为语义标签，与任务中的目标区域对应
        position=(-0.4, -0.5, 0),  # 放置在环境中的合适位置
        scale=(0.15, 0.15, 0.05),  # 稍微扁平一些，作为"区域"而不是物体
        color=torch.tensor(np.array([0, 0, 1])),  # 蓝色立方体
    )
    
    # 添加绿色立方体
    green_cube = CubeConfig(
        object_id="green_cube",
        semantic_label="cube",  # 使用"cube"作为语义标签
        position=(0, 0.83, 0),  # 放置在环境中的另一个位置
        scale=(0.1, 0.1, 0.1),  # 与红色立方体大小相同
        color=torch.tensor(np.array([0, 0.18, -26])),  # 绿色立方体
    )
    brown_cube = CubeConfig(
        object_id="brown_cube",
        semantic_label="brown_cube",
        position=(-0.64221, -0.90861, 0.125),
        scale=(0.200, 0.65, 0.2),
        color=torch.tensor([0.8, 0.5, 0.2]),
    )
    
    # 添加视觉导航所需的物体
    wine = UsdObjectConfig(
        object_id="wine_01",
        file_path="wine/wine.usd",
        semantic_label="wine",
        position=(-0.52, 0.35, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    
    milk = UsdObjectConfig(
        object_id="milk_01",
        file_path="milk/milk.usd",
        semantic_label="milk",
        position=(-0.52, 0.56, 0.23),
        orient=(0.70711, 0, 0, -0.70711),
        mass=0.01,
    )
    
    objects = [apple, plate, table, bed, cabinet, closet, fridge, sofa_2, coffee_table_01, dining_chair, coffee_table_02]
    for item in objects:
        env.add_obj_from_usd(item)
    
    # 添加视觉导航物体
    env.add_obj_from_usd(wine)
    env.add_obj_from_usd(milk)
    
    env.add_cube(red_cube)  # 添加红色立方体（可移动物体）
    env.add_cube(blue_cube)  # 添加蓝色立方体（目标区域）
    env.add_cube(green_cube)  # 添加绿色立方体
    env.add_cube(brown_cube)


def setup_challenge_env(start_position: torch.tensor, start_orient: torch.tensor):
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "challenge" scene
    default_env_cfg["scene"]["folder_name"] = "challenge"
    default_env_cfg["scene"]["file_name"] = "challenge_scene.usd"

    # Set the number of environments (robots) to 1
    default_env_cfg["env"]["num_robots"] = 1

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    # Add objects to the environment
    add_objects_to_challenge_env(env)

    # Load robot with the configuration
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    robot_cfg.update({"has_camera": True, "resolution": (640, 480)})
    
    if not robot_cfg.get("has_led", False):
        robot_cfg["has_led"] = True
    
    # 添加接触传感器
    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True
    
    env.load_robot(robot_cfg)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()
    
    # Get the robot and set its initial pose (position and orientation)
    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=start_position,
        orientations=start_orient,
    )
    
    # Adjust camera parameters for this task
    cameras = robots.get_camera()
    for robot_id in range(env.num_robots):
        cameras.set_local_pose(
            robot_id,
            np.array([0.1, 0.0, 0.001]),
            np.array([0.55, 0.444, -0.444, -0.55]),
            "usd",
        )
        cameras.set_focal_length(robot_id, 0.4)
        cameras.set_clipping_range(robot_id, 0.001, 1000000)
    
    for _ in range(10):  # wait for env initialize, get camera ready
        env.step()

    return env
