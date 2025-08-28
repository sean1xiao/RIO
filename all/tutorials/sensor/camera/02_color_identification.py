import numpy as np
import torch

import pr2
from pr2.envs import Env
from pr2.motion_generator import ActionName, action_register
from pr2.object import CubeConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial focuses on a simple color identification task
using the RGB readings of the camera.
The robot is expected to do different motions based on the color.

The actions are retrieved from the action database, which can be
found in the `pr2.motion_generator` module.
"""


def classify_average_color(r, g, b):
    """
    Classify the dominant color based on RGB values.

    Args:
        r (int): Red channel value.
        g (int): Green channel value.
        b (int): Blue channel value.

    Returns:
        str: The dominant color ("Red", "Green", "Blue") or "Unknown"
        if no single color dominates.
    """
    if r > g and r > b:
        return "Red"
    if g > r and g > b:
        return "Green"
    if b > r and b > g:
        return "Blue"
    return "Unknown"


def main():
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")
    if not robot_cfg.get("has_camera", False):
        robot_cfg["has_camera"] = True
        robot_cfg["resolution"] = (5, 5)
    env = Env()
    env.load_robot(robot_cfg)
    robot = env.get_robot()

    # Add a cube with different colors to the environment
    # change the color parameter
    # red:   (1, 0, 0)
    # green: (0, 1, 0)
    # blue:  (0, 0, 1)
    wall = CubeConfig(
        object_id="wall",
        semantic_label="cube",
        position=(0.5, 0.0, 0.25),
        scale=(0.3, 0.3, 0.3),
        color=torch.tensor([0.0, 0.0, 1.0]),
    )
    env.add_cube(wall)
    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or scene.
    env.reset()
    action_database = action_register.action_database

    action = np.zeros((env.num_robots, env.num_actions))
    motion_sequence = None
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        # get the RGB readings from the camera
        rgb_data = robot.get_obs("rgb", 0)
        if rgb_data is not None:
            mean_rgb = np.mean(rgb_data, axis=(0, 1)).astype(int)
            r, g, b = mean_rgb
            classified_colors = classify_average_color(r, g, b)
            print(f"[INFO]: The color is {classified_colors}")

            if classified_colors == "Red":
                motion_sequence = action_database[ActionName.WAVE_HANDS].motion_sequence
            elif classified_colors == "Green":
                motion_sequence = action_database[ActionName.GRAB_CUBE].motion_sequence

            elif classified_colors == "Blue":
                motion_sequence = action_database[
                    ActionName.PUT_CUBE_DOWN
                ].motion_sequence

            while motion_sequence:
                action = motion_sequence.popleft()
                env.step(action)

        env.step(action)


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
