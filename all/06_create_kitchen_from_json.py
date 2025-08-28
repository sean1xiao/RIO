import json

import pr2
from pr2.envs import Env
from pr2.object import UsdObjectConfig
from pr2.pathcfg import DataPath, load_config

"""
This tutorial explains how to create and customize a kitchen scene in the PR2
environment by adding USD objects from a metadata JSON file and save
your customize scene.

For this tutorial, we provide a simplified kitchen.usd
as the background. You can modify the JSON file to define USD
objects and customize the scene to your needs.

Steps Overview:
    1. **Start with simplified background**:
    Start with the provided `kitchen.usd` as the scene background.
    2. **Add USD Objects from Metadata**:
    Use a metadata JSON file to specify the objects to add to the scene. Each object in the metadata should include:
        - **Object ID**: A unique identifier for the object.
        - **File Path**: Path to the USD file representing the object.
        - **Semantic Label**: A descriptive label for the object.
        - **Position**: The object's position in the scene (x, y, z).
        - **Orientation**: The object's orientation (quaternion w, x, y, z).
    3. **Save your custom kitchen scene**:
        ```python
        scene = env.get_scene()
        # Save the current scene to data/scene/my_scene/my_kitchen.usd
        scene.save(folder_name="my_scene", file_name="my_kitchen.usd")
        ```
Notes:
    - Objects in the kitchen.usd file are not interactable.
    - The demo kitchen scene (kitchen_demo.usd) contains interactable objects
        for reference.
"""


def add_objects_to_env(env):
    with open(
        f"{DataPath.scene}/kitchen/kitchen_metadata.json", "r", encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    for obj in metadata:
        scale = obj.get("scale", None)
        usd_object = UsdObjectConfig(
            object_id=obj["object_id"],
            file_path=obj["file_path"],
            semantic_label=obj["semantic_label"],
            position=tuple(obj["position"]),
            orient=tuple(obj["orient"]),
            scale=scale,
        )
        env.add_obj_from_usd(usd_object)


def main():
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"
    default_env_cfg["scene"]["file_name"] = "kitchen.usd"

    env = Env(default_env_cfg)
    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or scene.
    add_objects_to_env(env)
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
