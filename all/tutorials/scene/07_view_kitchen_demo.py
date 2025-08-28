import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config

"""Tutorial: Loading a Custom Scene into PR2

This script demonstrates how to load a custom scene into the PR2 simulation
environment. In this example, the `kitchen_demo.usd` scene is used.

Also, you can load a custom scene created in the tutorial
`06_create_kitchen_from_json`. To do this, replace the following parameters:
    folder_name="my_scene", file_name="my_kitchen.usd"
"""


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen_demo" scene
    default_env_cfg["scene"]["folder_name"] = "kitchen"  # "my_scene"
    default_env_cfg["scene"]["file_name"] = "kitchen_demo.usd"  # "my_kitchen.usd"

    # Initialize the environment with the configuration
    env = Env(default_env_cfg)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    while pr2.app.is_running():
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step()


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
