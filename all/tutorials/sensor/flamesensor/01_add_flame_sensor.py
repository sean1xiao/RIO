import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config

"""
Flame Sensor Tutorial

This tutorial demonstrates how to add flame sensor to a robot
To enable the flame sensor, in biped_aelos_cfg.yaml,
set the has_flame_sensor flag to True.
"""


def main():
    env = Env()
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    if not robot_cfg.get("has_flame_sensor", False):
        robot_cfg["has_flame_sensor"] = True

    env.load_robot(robot_cfg)

    # IMPORTANT: Always call `env.reset()` after initializing the environment
    # and loading the robot or any other objects.
    env.reset()

    action = None
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step(action)


if __name__ == "__main__":
    main()
    pr2.app.close()
