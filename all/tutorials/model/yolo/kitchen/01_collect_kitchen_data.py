import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.models import DataCollector
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to efficiently collect RGB images
and bounding box data from a robot's camera, convert the data into
the COCO format, and automatically generate a YOLO-compatible data
configuration file.

The tutorial includes the following steps:
1. Capture Data: Use `robots.get_obs()` to collect RGB images and bounding
    box data from the robot's camera. In this example, we use Robot_0 to
    collect data.

2. Save in COCO Format: Call `yolo_dc.save_coco()` to convert the collected
    data into COCO format and save it automatically in the
    directory: `/TongVerse/output/models/yolo`.

3. Generate Data Configuration File: Once data collection is complete,
    use yolo_dc.generate_data_config() to create a YOLO data configuration
    file. This file will also be saved automatically in the
    directory: `/TongVerse/output/models/yolo`

Note:
    - To ensure the object semantic label and id consistent with pretrained model,
    load the pretrained data yaml file when initializing the `DataCollector()` during
    data collection. In this tutorial, since we are using `yolov8s-worldv2` as the
    pretrained model in the training process, thus we use `coco8.yaml` when initialing
    the `DataCollector()`

    - Always call `generate_data_config()` after completing data collection.
    Failure to do so will result in the collected data label being cleared
    from memory.

    - While this tutorial uses the kitchen demo scene, you can create and
    use your own custom kitchen demo scene. For guidance, refer to the
    Tutorial Scene section.
"""

START_POSITION = torch.tensor([-0.85, 0.51, 0.21])
START_ORIENT = torch.tensor([0, 0, 0, 1])
ROBOT_COLLECT_DATA = 0


def get_image_from_camera(robots):
    rgb = robots.get_obs("rgb", ROBOT_COLLECT_DATA)
    bbox = robots.get_obs("bounding_box_2d_tight", ROBOT_COLLECT_DATA)
    return rgb, bbox


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"
    default_env_cfg["scene"]["file_name"] = "kitchen_demo.usd"

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_camera", None):
        robot_cfg["has_camera"] = True
        robot_cfg["resolution"] = (640, 640)  # yolo defaults to 640

    env.load_robot(robot_cfg)

    env.reset()

    robots = env.get_robot()

    # NOTE: In the tutorial for the kitchen/03_train,
    # we are going to use yolov8s-worldv2 as the pretrained model,
    # thus here we initialize with "coco8.yaml" which is the official
    # data yaml file of yolov8s-worldv2.pt

    yolo_dc = DataCollector(pretrained_yaml_path=f"{DataPath.yolo}/coco8.yaml")
    img_width, img_height = robots.get_camera_resolution()
    yolo_dc.set_image_size(img_width, img_height)

    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )

    # Initialize the keyboard command input handler after reset env
    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT)
    kb_input.initialize()

    # Initialize action array for the robots (1 robots, 17 dof each)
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
            action = motion_sequence.popleft()
            env.step(action)
            rgb, bbox = get_image_from_camera(robots)
            yolo_dc.save_coco(bbox, rgb)
            if not motion_sequence:
                print(f"Robot_{robot_id} {action_name}")

        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        env.step(action)

    # - Always call `generate_data_config()` after completing data collection.
    # - Failure to do so will result in clearing the data from memory.
    yolo_dc.generate_data_config(file_name="my_kitchen_data.yaml")


if __name__ == "__main__":
    main()
    pr2.app.close()
