import re

import numpy as np

import pr2
from pr2.envs import Env
from tutorials.motion.appendix_class import MotionGenerator

"""
This tutorial demonstrates how to load forward walking motion
saved in "appendix_walking_motion.src"

- The motion has to be converted using the hardware joint order and offsets.

- The module can also be integrated into the motion generator class in the
appendix_class.py

- In line 63 "num_pts = int(400 / speed) + 1", this is an abstract mapping
you can change it to a more accurate mapping based on the real robot's speed
and the number of points in the motion sequence.

"""


motor_offset = np.array(
    [100, 100, 100, 100, 100, 100, 93, 100, 107, 100, 55, 100, 145, 124, 76, 100, 100]
)


def load_motion_from_file(filename):
    """
    Load a motion sequence from a file, reverse the conversion, and populate
    the motion_sequence attribute.
    """
    with open(filename, "r", encoding="utf-8") as file:
        content = file.read()

    motion_sequence = []
    initial_positions = []
    # Regular expression pattern to match SPEED and MOTOR commands
    pattern = r"SPEED (\d+)((?:\nMOTOR[A-E],[^\n]+)+)"

    # current_speed = None
    # servo ids that require 200 subtraction
    conversion_ids = [4, 2, 1, 15, 14, 13, 8, 5]
    # mapping from servo ID to joint index
    joint_reorder_idx = [16, 10, 4, 13, 9, 11, 3, 14, 8, 12, 2, 15, 7, 1, 6, 0, 5]

    # Find all matches for SPEED and MOTOR commands
    matches = re.findall(pattern, content)

    for i, match in enumerate(matches):
        speed = int(match[0])  # Extract the SPEED value
        motor_block = match[1]  # Get the block of motor commands

        # Extract all motor values in the block
        motors = re.findall(r"MOTOR[A-E],([\d,]+)", motor_block)

        # Flatten and parse the motor values
        motor_values = np.array(
            [int(value) for motor in motors for value in motor.split(",")]
        )

        # Reverse the conversion for the joint values
        motor_values[conversion_ids] = 200 - motor_values[conversion_ids]
        joint_values = motor_values[joint_reorder_idx] - motor_offset

        if i == 0:
            initial_positions = joint_values.tolist()
        else:
            num_pts = int(400 / speed) + 1
            motion_sequence.append((joint_values.tolist(), num_pts))

    print(f"Motion sequence loaded from '{filename}'")

    return initial_positions, motion_sequence


def main():
    env = Env()
    env.load_robot()
    env.reset()

    initial_positions, motion_sequence = load_motion_from_file(
        "tutorials/motion/appendix_walking_motion.src"
    )

    walking_motion = MotionGenerator(initial_positions, motion_sequence)
    walking_motion.update_trajectory()
    action_lst = walking_motion.get_full_trajectory()

    action = None
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        # pop up the leftest joint positions from the full trajectory
        if action_lst:
            action = action_lst.pop(0)
        env.step(action)


if __name__ == "__main__":
    main()
    # close pr2
    pr2.app.close()
