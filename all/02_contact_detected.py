import torch

import pr2
from pr2.envs import Env
from pr2.object import CubeConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates the conditions required to trigger the contact
sensor and the light effect.

1. To add contact sensor to the robot, set `has_contact_sensor` to `True`
in the `biped_aelos_cfg.yaml`.

2. To enable light effect on the contact sensor, modify the
`default_env_cfg.yaml` file. In the 'events' section of the configuration,
add "ContactEvent". Important: "ContactEvent" is **case-sensitive** and
must be typed exactly as shown.


The contact sensor is located on the robot's chest and is activated
when it detects a contact force. In this example, we demonstrate how to
activate the sensor by striking a cube.

To interact with the cube, hold down the Shift key, then click and drag it
to make contact with the sensor on the robot's chest

When the contact sensor is triggered, the red light turns on.
Triggering it again will turn the red light off, and this process will
repeat continuously.

"""

START_POSITION = torch.tensor([[0, 0.1, 0.2]])
START_ORIENT = torch.tensor([[1, 0, 0, 0]])


def main():
    # Load the environment configuration file and enable contact sensor event
    env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")
    # Enable contact sensor event in the configuration
    env_cfg["events"] = "ContactEvent"
    env = Env(env_cfg)

    # Load the robot configuration and ensure it includes a contact sensor
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True

    env.load_robot(robot_cfg)

    blue_cube = CubeConfig(
        object_id="blue_cube",
        semantic_label="cube",
        position=(0.2, 0.08, 0.0),
        orient=(1, 0, 0, 0),
        mass=0.01,
        scale=(0.1, 0.1, 0.32),
        color=torch.tensor([0.0, 0.0, 1.0]),
    )
    env.add_cube(blue_cube)
    # Get the robot from the environment
    robots = env.get_robot()

    # Note: always call env.reset() after adding robot into the env
    env.reset()

    # WARNING: You MUST set the robot's initial position and orientation AFTER calling `env.reset()`.
    # Otherwise, the robot's initial pose will be set according to the root state configuration
    # in `biped_aelos_cfg.yaml`.
    robots.set_root_poses_w(
        positions=START_POSITION,
        orientations=START_ORIENT,
    )

    while pr2.app.is_running:
        env.step()
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break


if __name__ == "__main__":
    main()
    pr2.app.close()
