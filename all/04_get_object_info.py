from prettytable import PrettyTable

import pr2
from pr2.envs.env import Env
from pr2.object import CubeConfig, UsdObjectConfig

""""
This script demonstrates how to add objects
(like an apple and a cube) into the PR2, retrieve their properties
(such as position, orientation, scale, and mass), and print these
properties in a table format.

Note: For more details on the available APIs
refer to the object class
"""


def add_objects_to_env(env):
    red_cube = CubeConfig(
        object_id="red_cube",  # Note: object_id should be unique
        semantic_label="cube",
        position=(0.0, 0, 0.0),
        orient=(1, 0, 0, 0),
        scale=(0.05, 0.05, 0.05),
        mass=0.1,  # in kg
    )
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(0.15, 0, 0),
        orient=(0, 0, 1, 0),
        mass=0.01,
    )
    env.add_obj_from_usd(apple)
    env.add_cube(red_cube)


def create_table(apple, cube):
    apple_pos_w = apple.get_world_pose()[0]
    apple_orient_w = apple.get_world_pose()[1]

    apple_pos = apple.get_local_pose()[0]
    apple_orient = apple.get_local_pose()[1]

    apple_scale_w = apple.get_world_scale()
    apple_scale = apple.get_local_scale()

    apple_mass = apple.get_mass()

    cube_pos_w = cube.get_world_pose()[0]
    cube_orient_w = cube.get_world_pose()[1]

    cube_pos = cube.get_local_pose()[0]
    cube_orient = cube.get_local_pose()[1]

    cube_scale_w = cube.get_world_scale()
    cube_scale = cube.get_local_scale()

    cube_mass = cube.get_mass()

    table = PrettyTable()
    table.field_names = [
        "Object",
        "Semantic Label",
        "World Position",
        "World Orientation",
        "Local Position",
        "Local Orientation",
        "World Scale",
        "Local Scale",
        "Mass",
    ]

    table.add_row(
        [
            apple.object_id,
            apple.semantic_label,
            apple_pos_w,
            apple_orient_w,
            apple_pos,
            apple_orient,
            apple_scale_w,
            apple_scale,
            apple_mass,
        ]
    )
    table.add_row(
        [
            cube.object_id,
            cube.semantic_label,
            cube_pos_w,
            cube_orient_w,
            cube_pos,
            cube_orient,
            cube_scale_w,
            cube_scale,
            cube_mass,
        ]
    )
    return table


def main():
    """Main function."""
    # Initialize Env
    env = Env()
    add_objects_to_env(env)
    # Note: always call env.reset() after adding objects into the env

    env.reset()
    apple = env.get_object_by_id("apple_01")
    cube = env.get_object_by_id("red_cube")

    table = create_table(apple, cube)
    print(table)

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
