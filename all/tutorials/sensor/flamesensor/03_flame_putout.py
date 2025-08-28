import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.pathcfg import DataPath, load_config

"""
Flame Sensor and Fire Extinguishing Tutorial

This tutorial demonstrates how to activate the flame effect, trigger the flame sensor,
and rotate the fan on a robot to put out a fire.

Follow these steps:

1. To enable the flame sensor on the robot, set `has_flame_sensor` to `True`
   in the `biped_aelos_cfg.yaml` file.

2. To activate the flame effect, modify the `default_env_cfg.yaml` file.
   In the 'scene' section, set:
   - `folder_name` to "kitchen"
   - `file_name` to "kitchen.usd"
   Then, call `scene.add_flame()` to activate the flame effect.

3. To enable the fire extinguishing effect when rotating fan,
   modify the `default_env_cfg.yaml` file. In the `events` section, add:
   - `"FlameEvent"`

Notes:
- The flame sensor is triggered when the robot is within a 30-degree angle and
    0.3 meters from the flame.
  (These thresholds can be adjusted in the `biped_aelos_cfg.yaml` file.)

- You can control the robot's movement using keyboard inputs to move it
    forward or backward.

- Once a flame is detected,call robots.rotate_fans() to put out the flame.

- If the fans are positioned correctly to face the flame and continue running,
the fire will be extinguished.
"""

START_POSITION = torch.tensor([[-1.95, 0.4, 0.22]])
START_ORIENT = torch.tensor([[0.7, 0, 0, 0.7]])


def main():
    env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    env_cfg["scene"]["folder_name"] = "kitchen"
    env_cfg["scene"]["file_name"] = "kitchen.usd"
    env_cfg["events"] = "FlameEvent"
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
