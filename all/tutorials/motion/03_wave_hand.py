import numpy as np

import pr2
from pr2.envs import Env

"""
This tutorial demonstrates how to develop hand waving motion
using the PR2 (Robot) framework.
Integrate the motion generation into a general class

Note that both the joint order and joint zero positions
in simulation is different from the real robot.

All joint positions are converted from degrees to radians
"""


class MotionGenerator:
    def __init__(self, initial_positions, motion_sequence):
        self.initial_positions = initial_positions
        self.motion_sequence = motion_sequence
        self.full_trajectory = []

    def interpolate_trajectory(self, start_pos, end_pos, steps):
        """
        Generate a continuous trajectory between two position states.
        """
        return [
            np.linspace(start, end, steps)
            for start, end in zip(start_pos, end_pos, strict=False)
        ]

    def update_trajectory(self):
        """
        Collect the full trajectory.
        """
        # Initialize the full trajectory with the starting positions
        joint_initial = np.array(self.initial_positions) * np.pi / 180
        self.full_trajectory.append(joint_initial)

        # Iterate through the motion sequence
        for target_pos, speed in self.motion_sequence:
            # Generate a continuous trajectory from the initial positions to the target positions
            trajectory = self.interpolate_trajectory(
                self.initial_positions, target_pos, int(speed) + 1
            )

            # Append the trajectory to the full trajectory
            for positions in zip(*trajectory, strict=False):
                # convert to radians and subtract the hardware offset
                joint_pos = np.array(positions) * np.pi / 180
                self.full_trajectory.append(joint_pos)  # Store each step

            # Update the initial positions to the last target positions
            self.initial_positions = target_pos

    def get_full_trajectory(self):
        """
        Returns the full trajectory as a list of all intermediate positions.
        """
        return self.full_trajectory


def main():
    env = Env()
    env.load_robot()
    env.reset()

    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]

    # define the hand waving motion sequences
    phase1 = [0, 0, 0, 5, 0, 75, 0, -75, 0, 25, 0, -25, 0, 0, 0, 0, 0]
    phase2 = [0, 20, 0, 35, 0, 75, 0, -75, 0, 20, 0, -25, 0, 0, 0, 0, 0]
    phase3 = [0, 0, 0, 0, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase4 = [0, -35, 0, -20, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase5 = [0, 0, 0, 0, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase6 = [0, 20, 0, 35, 0, 75, 0, -75, 0, 20, 0, -25, 0, 0, 0, 0, 0]
    phase7 = [0, 0, 0, 0, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase8 = [0, -35, 0, -20, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase9 = [0, 0, 0, 0, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase10 = [0, 0, 0, 0, 0, 75, 0, -75, 0, 20, 0, -15, 0, 0, 0, 0, 0]
    phase11 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    motion_sequence = [
        (phase1, 80),
        (phase2, 40),
        (phase3, 40),
        (phase4, 40),
        (phase5, 40),
        (phase6, 40),
        (phase7, 40),
        (phase8, 40),
        (phase9, 40),
        (phase10, 40),
        (phase11, 80),
    ]
    wave_motion = MotionGenerator(initial_positions, motion_sequence)
    wave_motion.update_trajectory()
    action_lst = wave_motion.get_full_trajectory()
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
