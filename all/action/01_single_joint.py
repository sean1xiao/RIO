import numpy as np

import pr2
from pr2.envs import Env

"""
This tutorial demonstrates how to load a robot which is fixed midair and
control joint positions using the PR2 (Robot) framework.

the robot configuration is loaded from biped_aelos_cfg.yaml where
"root_state_cfg"
defines initial position and orientation of the robot root
"joint_cfg"
defines the joint configurations of the robot

Note that both the joint order and joint zero positions
in simulation is different from the real robot.

All joint positions are converted from degrees to radians
"""


def main():
    env = Env()
    env.load_robot()  # load from default robot config file
    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    action = (
        np.array(
            [
                0,  # head_yaw (19)    # 1
                0,  # l_arm_pitch (3)  # 2
                0,  # l_leg_roll (4)        # 3
                0,  # r_arm_pitch (11)      4
                0,  # r_leg_roll (12)     5
                60,  # l_arm_roll (2)     6
                0,  # l_leg_pitch (5)    7
                0,  # r_arm_roll (10)    8
                0,  # r_leg_pitch (13)   9
                0,  # l_hand_roll (1)   10
                0,  # l_knee_pitch (6)  11
                0,  # r_hand_roll (9)   12
                0,  # r_knee_pitch (14)  13
                0,  # l_foot_pitch (7)   14
                0,  # r_foot_pitch (15)   15
                0,  # l_foot_roll (8)     16
                0,  # r_foot_roll (16)   17
            ]
        )
        * np.pi
        / 180
    )

    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        env.step(action)


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
