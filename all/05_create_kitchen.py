import pr2
from pr2.envs import Env
from pr2.object import UsdObjectConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to create a simple kitchen scene
in the PR2 environment by adding USD objects and save
your customize scene.

For this tutorial, we provide a simplified kitchen.usd
as the background.

You can add USD objects to this simplified background
(as shown in previous tutorials) and customize your own kitchen scene.

Note:
1. All objects in the simplified kitchen.usd are not interactable.
2. We also provide a demo kitchen scene with interactable objects
for your reference.
You can find it at data/scene/kitchen/kitchen_demo.usd
"""


def add_objects_to_env(env):
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(-0.454, 0.707, 0.2),
        orient=(0.70241, 0.71177, 0, 0),
        mass=0.01,
    )

    plate = UsdObjectConfig(
        object_id="plate_02",
        file_path="dinner_ware/plate.usd",
        semantic_label="plate",
        position=(-0.454, 0.7098, 0.183),
        mass=0.01,
    )
    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(-0.84, -0.70, 0),
        orient=(0.70711, 0.0, 0, 0.70711),
        mass=0.01,
    )

    env.add_obj_from_usd(apple)
    env.add_obj_from_usd(plate)
    env.add_obj_from_usd(table)


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"
    default_env_cfg["scene"]["file_name"] = "kitchen.usd"

    env = Env(default_env_cfg)
    add_objects_to_env(env)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or scene.

    env.reset()

    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step()

    scene = env.get_scene()
    # Save the current scene to PR2/data/scene/my_scene/my_kitchen.usd
    scene.save(folder_name="my_scene", file_name="my_kitchen.usd")


if __name__ == "__main__":
    main()
    pr2.app.close()
