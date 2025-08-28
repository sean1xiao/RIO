import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to add a contact sensor to a robot
To enable the contact sensor, follow these steps:

In biped_aelos_cfg.yaml, set the has_contact_sensor flag to True

By default, the has_contact sensor flag is set to False.
"""


def main():
    env = Env()
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    if not robot_cfg.get("has_contact_sensor", False):
        robot_cfg["has_contact_sensor"] = True

    env.load_robot(robot_cfg)
    # Note: always call env.reset() after adding robot into the env
    env.reset()
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step()


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
