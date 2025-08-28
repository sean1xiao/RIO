import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config

"""
This tutorial demonstrates how to retrieve the camera information
"""


def main():
    env = Env()
    robot_cfg = load_config(f"{DataPath.cfg}/biped_aelos_cfg.yaml")

    if not robot_cfg.get("has_camera", None):
        robot_cfg["has_camera"] = True
        robot_cfg["resolution"] = (256, 256)

    env.load_robot(robot_cfg)
    # Note: always call env.reset() after adding robot into the env
    env.reset()
    robots = env.get_robot()
    cam_local_pose = robots.get_camera_local_pose()
    cam_intrinsics_matrix = robots.get_camera_intrinsics_matrix()
    resolution = robots.get_camera_resolution()
    print(f"[INFO] Camera Local Pose: \n {cam_local_pose}")
    print(f"[INFO] Camera Intrinsics Matrix: \n{cam_intrinsics_matrix}")
    print(f"[INFO] Camera Resolution: \n {resolution}")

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
