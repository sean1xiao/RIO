import pr2
from pr2.envs.env import Env
from pr2.object import UsdObjectConfig

"""
This script demonstrates how to load and add a 3D object
(in this case, an apple) from a USD file into the PR2
environment. The apple object is defined with various properties,
such as position, orientation, and mass, before being added to the scene.

Note: The USD object assets, including the apple model used in this tutorial,
are provided under the /data/scene/objects folder.

All the USD objects we provide have been pre-processed to
fit the size of Aelos. Therefore, we do not recommend changing
the scale of these USD objects.
"""


def main():
    """Main function."""
    # Initialize Env
    env = Env()
    # Add apple from usd file into the scene
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(0, 0, 0),
        orient=(1, 0, 0, 0),
        mass=0.01,
    )

    env.add_obj_from_usd(apple)
    # Note: always call env.reset() after adding objects into the scene
    env.reset()
    # Simulate physics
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
