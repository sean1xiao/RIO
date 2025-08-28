import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.models import DataCollector
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.object import CubeConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to collect RGB images and bounding box data
from a robot's camera. It also explains how to save the collected data in the
COCO format and generate a configuration file automatically. This configuration
file is essential for training YOLO object detection models.

Steps Overview:
    - Data Collection: Use the `robots.get_obs()` method to capture RGB images
        and bounding box data from the robot's camera. In this example, we
        use Robot_0 to collect data.

    - Save Data in COCO Format: Use the yolo_dc.save_coco() method to convert
    the collected data into COCO format. The data will be saved in the
    directory: `/TongVerse/output/models/yolo`.

    - Generate Configuration File: Once data collection is complete, use the
    `yolo_dc.generate_data_config()` method to create a configuration file.
    This file will also be saved in `/TongVerse/output/models/yolo`.

Notes:
    - Always call the generate_data_config() method after data collection to
    ensure the configuration file is created. If skipped, all data labels might
    be cleared from memory.
    - Scene Setup: This example demonstrates adding a red and green cube to
    the environment for the robot to interact with. Feel free to modify the
    objects and their positions to suit your application.
"""

START_POSITION = torch.tensor([[0.0, -0.592, 0.194], [0.0, 0.593, 0.194]])
START_ORIENT = torch.tensor([[0.7, 0, 0, -0.7], [0.7, 0, 0, -0.7]])
ROBOT_ID_COLLECT_DATA = 0


def get_image_from_camera(robots):
    rgb = robots.get_obs("rgb", ROBOT_ID_COLLECT_DATA)
    bbox = robots.get_obs("bounding_box_2d_tight", ROBOT_ID_COLLECT_DATA)
    return rgb, bbox


def add_objects_to_scene(env):
    red_cube = CubeConfig(
        object_id="red_cube",
        semantic_label="red_cube",
        position=(0.44, -1.167, 0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([1.0, 0.0, 0.0]),
    )
    green_cube = CubeConfig(
        object_id="green_cube",
        semantic_label="green_cube",
        position=(0.0, -1.167, 0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([0, 0.18, -26]),
    )
    blue_cube = CubeConfig(
        object_id="blue_cube",
        semantic_label="blue_cube",
        position=(-0.44, -1.167, 0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([0, 0.0, 1]),
    )

    env.add_cube(red_cube)
    env.add_cube(green_cube)
    env.add_cube(blue_cube)


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "pick_place" scene
    default_env_cfg["scene"]["folder_name"] = "pick_place"
    default_env_cfg["scene"]["file_name"] = "pick_place.usd"

    # Set the number of environments (robots) to 2
    default_env_cfg["env"]["num_robots"] = 2

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_camera", None):
        robot_cfg["has_camera"] = True
        robot_cfg["resolution"] = (640, 480)

    env.load_robot(robot_cfg)
    add_objects_to_scene(env)

    env.reset()

    robots = env.get_robot()
    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )

    cameras = robots.get_camera()
    cameras.set_local_pose(
        ROBOT_ID_COLLECT_DATA,
        np.array([0.1, 0.0, 0.001]),
        np.array([0.55, 0.444, -0.444, -0.55]),
        "usd",
    )
    cameras.set_focal_length(ROBOT_ID_COLLECT_DATA, 0.4)
    cameras.set_clipping_range(ROBOT_ID_COLLECT_DATA, 0.001, 1000000)

    # NOTE: In the `pickplace/03_train` tutorial, we will use the kitchen model
    # trained in earlier tutorials as our pretrained model. To ensure compatibility,
    # we initialize the `DataCollector` with the corresponding pretrained kitchen
    # data YAML file.
    #
    # This ensures that the object labels and IDs are consistent with the kitchen model
    # and its training data.

    yolo_dc = DataCollector(
        pretrained_yaml_path=f"{DataPath.yolo}/pretrained_kitchen_data.yaml"
    )
    img_width, img_height = robots.get_camera_resolution()
    yolo_dc.set_image_size(img_width, img_height)

    # Initialize the keyboard command input handler after reset env
    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT)
    kb_input.initialize()

    # Initialize action array for the robots (2 robots, 17 dof each)
    action = np.zeros((env.num_robots, env.num_actions))

    while pr2.app.is_running:
        kb_input.get_keyboard_cmd()
        action_cmd = kb_input.action_cmd
        action_name, robot_id, motion_sequence = (
            action_cmd[0],
            action_cmd[1],
            action_cmd[2],
        )

        # execute motion sequence for each frame
        while motion_sequence:
            action[robot_id, :] = motion_sequence.popleft()
            env.step(action)
            if robot_id is not None and not motion_sequence:
                print(f"Robot_{robot_id} {action_name}")
            rgb, bbox = get_image_from_camera(robots)
            yolo_dc.save_coco(bbox, rgb)

        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        env.step(action)

    # - Always call `generate_data_config()` after completing data collection.
    # - Failure to do so will result in clearing the data from memory.
    yolo_dc.generate_data_config(file_name="my_data.yaml")


if __name__ == "__main__":
    main()
    pr2.app.close()
