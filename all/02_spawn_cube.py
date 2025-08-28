import torch

import pr2
from pr2.envs.env import Env
from pr2.object import CubeConfig

"""
This tutorial script demonstrates how to
1. Create and configure objects (like the cube) programmatically.
2. Add these objects into a simulation scene.

CubeConfig is used to configure the cube's properties, including:
* object_id: A unique identifier for the cube.
* semantic_label: A label that describes the object,
    here it is "cube".
* position: The cube's position in the world frame
    (set at the origin: (0.0, 0, 0.0)).
* orient: The cube's orientation, represented by a
    quaternion (set to (1, 0, 0, 0) for no rotation).
* mass: The cube's mass (set to 0.01 kg).
* scale: The cube's scale (by default in meters)
* color: The cube's color, here it's red
    (defined as a tensor with RGB values [1.0, 0.0, 0.0]).
"""


def main():
    """Main function."""
    # Initialize Env
    env = Env()
    # Create a cube
    red_cube = CubeConfig(
        object_id="red_cube",
        semantic_label="cube",
        position=(0.0, 0, 0.0),
        orient=(1, 0, 0, 0),
        mass=0.01,
        scale=(0.1, 0.1, 0.1),
        color=torch.tensor([1.0, 0.0, 0.0]),
    )
    env.add_cube(red_cube)
    # Note: always call env.reset() after adding objects into the scene
    env.reset()

    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    pr2.app.close()
