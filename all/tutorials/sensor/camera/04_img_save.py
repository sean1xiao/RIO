import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.object import CubeConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to save images captured by robot cameras in
the PR2 simulation environment. It covers saving visual observations,
including RGB, Depth, and Semantic Segmentation, and json info from different robot
perspectives.

Users can control the robot's actions using a keyboard. In this example,
after each action is executed, the camera images are automatically saved

Images are saved in the PR2/output/ directory
"""

START_POSITION = torch.tensor([[0.0, -1.167, 0.194], [0.0, 0.593, 0.194]])
START_ORIENT = torch.tensor([[0.7, 0, 0, 0.7], [0.7, 0, 0, -0.7]])
ROBOT_0 = 0
ROBOT_1 = 1


def save_data_from_camera(robots):
    robots.save_obs("rgb", ROBOT_0)
    robots.save_obs("depth", ROBOT_0)
    robots.save_obs("semantic_segmentation", ROBOT_0)

    robots.save_obs("rgb", ROBOT_1)
    robots.save_obs("depth", ROBOT_1)
    robots.save_obs("semantic_segmentation", ROBOT_1)


def add_objects_to_scene(env):
    red_cube = CubeConfig(
        object_id="red_cube",
        semantic_label="cube",
        position=(0.0, -0.592, 0.0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([1.0, 0.0, 0.0]),
    )
    green_cube = CubeConfig(
        object_id="green_cube",
        semantic_label="cube",
        position=(0.33, 1.167, 0.0),
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([0, 0.18, -26]),
    )

    env.add_cube(red_cube)
    env.add_cube(green_cube)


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
        robot_cfg["resolution"] = (256, 256)

    env.load_robot(robot_cfg)
    add_objects_to_scene(env)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    robots = env.get_robot()
    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )

    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT)
    kb_input.initialize()

    # Initialize action array for the robots (2 robots, 17 dof each)
    action = np.zeros((env.num_robots, env.num_actions))
    robots = env.get_robot()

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
            # Save the last frame once the motion sequence is complete
            if robot_id is not None and not motion_sequence:
                save_data_from_camera(robots)
                print(f"Robot_{robot_id} {action_name}")

        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        env.step(action)


if __name__ == "__main__":
    main()
    pr2.app.close()
