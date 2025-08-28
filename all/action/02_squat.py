import numpy as np

import pr2
from pr2.envs import Env

"""
This tutorial demonstrates how to develop squat motion
using the PR2 (Robot) framework
and also show how to convert the motion to hardware commands.

Note that both the joint order and joint zero positions
in simulation is different from the real robot.

All joint positions are converted from degrees to radians
"""


def main():
    env = Env()
    # load from default robot config file
    env.load_robot()
    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or objects.
    env.reset()

    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]

    # the motion sequence is defined as (target_positions, num_pt)
    # "num_pt": The number of intermediate points between two positions in the
    # motion sequence. larger num_pt results in slower motion.
    phase_1 = [0, 0, 0, 0, 0, -70, 37, 70, -37, -20, 75, 20, -75, -47, 47, 0, 0]
    final_positions = initial_positions
    squat_sequence = [
        (phase_1, 100),
        (final_positions, 100),
    ]

    # iterate each phase and interpolate the trajectory
    full_trajectory = []
    for target_pos, num_pts in squat_sequence:
        trajectory = [
            np.linspace(start, end, int(num_pts) + 1)
            for start, end in zip(initial_positions, target_pos, strict=False)
        ]
        # Append the trajectory to the full trajectory
        for positions in zip(*trajectory, strict=False):
            joint_pos = np.array(positions) * np.pi / 180
            full_trajectory.append(joint_pos)  # Store each step

        # Update the initial positions to the last target positions
        initial_positions = target_pos

    action = None
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        # pop up the leftest joint positions from the full trajectory
        if full_trajectory:
            action = full_trajectory.pop(0)
        env.step(action)

    # convert the motion target positions to hardware commands
    motor_offset = np.array(
        [
            100,
            100,
            100,
            100,
            100,
            100,
            93,
            100,
            107,
            100,
            55,
            100,
            145,
            124,
            76,
            100,
            100,
        ]
    )
    joint_reorder_idx = [9, 5, 1, 2, 6, 10, 13, 15, 11, 7, 3, 4, 8, 12, 14, 16, 0]
    initial_motor_cmd = np.array(initial_positions) + motor_offset
    motor_cmds = [initial_motor_cmd[joint_reorder_idx]]
    for target_pos, _ in squat_sequence:
        motor_cmd = np.array(target_pos) + motor_offset
        motor_cmds.append(motor_cmd[joint_reorder_idx])
    print("================= Motor Commands ==================")
    print(motor_cmds)


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
