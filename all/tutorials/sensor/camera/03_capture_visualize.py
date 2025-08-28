import numpy as np
import pygame
import torch
from matplotlib import cm

import pr2
from pr2.envs import Env
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.object import CubeConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial focuses on capturing and visualizing images from robot cameras.
It demonstrates how to retrieve visual observations, such as RGB, Depth, and
Semantic Segmentation, from different robot perspectives.

Users can control the robot's actions using a keyboard. In this example,
after each action is executed, the camera images are automatically returned,
showing the current view from the robot's perspective.
"""

START_POSITION = torch.tensor([[0.0, -1.167, 0.194], [0.0, 0.593, 0.194]])
START_ORIENT = torch.tensor([[0.7, 0, 0, 0.7], [0.7, 0, 0, -0.7]])


def get_image_from_camera(robots, screen):
    positions = [
        (0, 0),
        (400, 0),
        (800, 0),  # RGB, Depth, Segmentation for Robot 0
        (0, 500),
        (400, 500),
        (800, 500),  # RGB, Depth, Segmentation for Robot 1
    ]
    rgb_0 = robots.get_obs("rgb", 0)
    depth_0 = robots.get_obs("depth", 0)
    seg_0 = robots.get_obs("semantic_segmentation", 0)

    rgb_1 = robots.get_obs("rgb", 1)
    depth_1 = robots.get_obs("depth", 1)
    seg_1 = robots.get_obs("semantic_segmentation", 1)

    image_size = (400, 400)
    if rgb_0 is not None:
        rgb_0_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(rgb_0, (1, 0, 2))), image_size
        )
        screen.blit(rgb_0_surface, positions[0])

    if depth_0 is not None:
        depth_0_colormap = cm.viridis(depth_0 / np.max(depth_0))
        depth_0_colormap = (depth_0_colormap[:, :, :3] * 255).astype(np.uint8)
        depth_0_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(depth_0_colormap, (1, 0, 2))),
            image_size,
        )
        screen.blit(depth_0_surface, positions[1])  # Adjust position as needed

    if seg_0 is not None:
        seg_0_colormap = cm.viridis(seg_0 / np.max(seg_0))
        seg_0_colormap = (seg_0_colormap[:, :, :3] * 255).astype(np.uint8)
        seg_0_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(seg_0_colormap, (1, 0, 2))),
            image_size,
        )
        screen.blit(seg_0_surface, positions[2])  # Display at desired position

    if rgb_1 is not None:
        rgb_1_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(rgb_1, (1, 0, 2))), image_size
        )
        screen.blit(rgb_1_surface, positions[3])

    if depth_1 is not None:
        depth_1_colormap = cm.viridis(depth_1 / np.max(depth_1))
        depth_1_colormap = (depth_1_colormap[:, :, :3] * 255).astype(np.uint8)
        depth_1_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(depth_1_colormap, (1, 0, 2))),
            image_size,
        )
        screen.blit(depth_1_surface, positions[4])  # Adjust position as needed

    if seg_1 is not None:
        seg_1_colormap = cm.viridis(seg_1 / np.max(seg_1))
        seg_1_colormap = (seg_1_colormap[:, :, :3] * 255).astype(np.uint8)
        seg_1_surface = pygame.transform.scale(
            pygame.surfarray.make_surface(np.transpose(seg_1_colormap, (1, 0, 2))),
            image_size,
        )
        screen.blit(seg_1_surface, positions[5])

    pygame.display.update()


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

    # Add camera to robot
    if not robot_cfg.get("has_camera", False):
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

    # Initialize the keyboard command input handler after reset env
    kb_input = KeyboardCmd(env, START_POSITION, START_ORIENT, (1200, 1000))
    kb_input.initialize()

    # Initialize action array for the robots (2 robots, 17 dof each)
    action = np.zeros((env.num_robots, env.num_actions))

    screen = kb_input.screen
    pygame.display.set_caption("Robot Camera Views")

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
            # Capture the last frame once the motion sequence is complete
            if robot_id is not None and not motion_sequence:
                get_image_from_camera(robots, screen)
                print(f"Robot_{robot_id} {action_name}")

        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        env.step(action)


if __name__ == "__main__":
    main()
    pr2.app.close()
