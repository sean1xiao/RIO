import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.pathcfg import DataPath, load_config

"""
Flame Sensor and Fan Tutorial
This tutorial explains the conditions required to extinguish a flame.
Unlike 03_flame_putout, this scene features two robots.

A flame will be extinguished if at least one robot faces it within a 30-degree
angle and is within 0.3 meters. When these conditions are met, the flame
sensor activates, triggering the fan to rotate and put out the fire.

In this example, you can use keyboard controls to move the robots toward the
flame, press `1` or `2` to switch between robots.


Note:
- To activate the flame effect, trigger the flame sensor, and enable fan
    rotation to extinguish the flame, follow the steps described in
  `tutorials/sensor/flamesensor/03_flame_putout.py`.
"""


START_POSITION = torch.tensor([[-1.95, 0.4, 0.22], [-1.95, 1.37, 0.22]])
START_ORIENT = torch.tensor([[0.7, 0, 0, 0.7], [0.7, 0, 0, -0.7]])


def main():
    env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    env_cfg["scene"]["folder_name"] = "kitchen"
    env_cfg["scene"]["file_name"] = "kitchen.usd"
    env_cfg["events"] = "FlameEvent"
    # Set up two robots in the environment
    env_cfg["env"]["num_robots"] = 2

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

    fire = env.get_object_by_id("wspy_fire")
    # initialize the keyboard input
    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT)
    kb_input.initialize()
    action = np.zeros((env.num_robots, env.num_actions))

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
        while motion_sequence:
            action[robot_id, :] = motion_sequence.popleft()
            env.step(action)
            if robot_id is not None and not motion_sequence:
                print(f"Robot_{robot_id} {action_name}")

        # Check if any robot detect flame
        flame_detecting_robot_id = robots.flame_detected()
        if flame_detecting_robot_id is not None:
            print("[INFO]: Flame sensor triggered, flame detected. Rotate Fan")
            # rotate the fans
            robots.rotate_fans(flame_detecting_robot_id)

        if not fire.is_on:
            print("[INFO]:Flame has been put out")

        env.step(action)


if __name__ == "__main__":
    main()
    pr2.app.close()
