import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to add a camera to a robot
To enable the camera, follow these steps:

In biped_aelos_cfg.yaml, set the has_camera flag to True
to enable the camera and specify the desired camera resolution.

By default, the has_camera flag is set to False to reduce
rendering overhead
"""


def main():
    env = Env()
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    if not robot_cfg.get("has_camera", False):
        robot_cfg["has_camera"] = True
        robot_cfg["resolution"] = (256, 256)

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
