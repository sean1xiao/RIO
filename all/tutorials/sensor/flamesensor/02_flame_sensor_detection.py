import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.motion_generator import ActionName, action_register
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.pathcfg import DataPath, load_config

"""
Flame Sensor Tutorial
This tutorial demonstrates how to activate the flame effect
and trigger a flame sensor on a robot.

Steps to follow:

1. To enable the flame sensor on the robot, set `has_flame_sensor` to `True`
in the `biped_aelos_cfg.yaml` file.

2. To activate the flame effect, modify the `default_env_cfg.yaml` file.
In the 'scene' section, set:
   - `folder_name` to "kitchen"
   - `file_name` to "kitchen.usd"
   Then, call `scene.add_flame()` to enable the flame effect.

Note:
1. The flame sensor is triggered when the robot approaches within 0.3 meters
of the flame. You can adjust this threshold value in the `biped_aelos_cfg.yaml` file.

2. In this example, you can use keyboard inputs to move the robot forward and backward.
When the robot detects the flame, it will wave its hands.
"""


START_POSITION = torch.tensor([[-1.95, 0.4, 0.22]])
START_ORIENT = torch.tensor([[0.7, 0, 0, 0.7]])


def main():
    env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    env_cfg["scene"]["folder_name"] = "kitchen"
    env_cfg["scene"]["file_name"] = "kitchen.usd"

    env = Env(config=env_cfg)
    scene = env.get_scene()
    scene.add_flame()

    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_flame_sensor", False):
        robot_cfg["has_flame_sensor"] = True

    env.load_robot(robot_cfg)

    # IMPORTANT: Always call `env.reset()` after initializing the environment
    # and loading the robot or any other objects.
    env.reset()
    robots = env.get_robot()

    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )
    # initialize the keyboard input
    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT)
    kb_input.initialize()
    action = np.zeros((env.num_robots, env.num_actions))
    wavehands = action_register.action_database[ActionName.WAVE_HANDS]

    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        # press up/down/left/right to control the robot
        # press 'r' to reset the robot to the initial position
        kb_input.get_keyboard_cmd()
        action_cmd = kb_input.action_cmd
        action_name, robot_id, motion_sequence = (
            action_cmd[0],
            action_cmd[1],
            action_cmd[2],
        )

        # Check if any robot detect flame
        flame_detecting_robot_id = robots.flame_detected()
        if flame_detecting_robot_id is not None:
            print("[INFO]: Flame sensor triggered, flame detected. Wave Hands")
            wavehands_motion_sequence = wavehands.motion_sequence
            while wavehands_motion_sequence:
                action[robot_id, :] = wavehands_motion_sequence.popleft()
                env.step(action)
                if robot_id is not None and not wavehands_motion_sequence:
                    print(f"Robot_{robot_id} {wavehands.name}")

        # execute motion sequence for each frame
        while motion_sequence:
            action[robot_id, :] = motion_sequence.popleft()
            env.step(action)
            if robot_id is not None and not motion_sequence:
                print(f"Robot_{robot_id} {action_name}")

        env.step(action)


if __name__ == "__main__":
    main()
    pr2.app.close()
