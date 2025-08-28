import pr2
from pr2.envs import Env
from tutorials.motion.appendix_class import MotionGenerator

"""
This tutorial demonstrates how to make the robot walk forward
Save the motion generator class as a separate file and import it here.
Additionally, the motion sequence is loaded from a JSON file.

Note that both the joint order and joint zero positions
in simulation is different from the real robot.

All joint positions are converted from degrees to radians
"""


def main():
    env = Env()
    env.load_robot()
    env.reset()

    # load the walking motion sequences
    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    phase1 = [0, 0, -10, 0, -6, -65, -2, 65, 0, -20, -7, 20, 1, 5, 0, -12, -11]
    phase2 = [0, -10, -14, -10, -6, -65, 32, 65, 0, -20, 40, 20, 1, -14, 0, -10, -13]
    phase3 = [0, -10, -14, -10, -6, -65, 20, 65, 0, -20, -18, 20, 1, 32, 1, -12, -11]
    phase4 = [0, -10, 7, -10, 12, -65, 7, 65, 22, -20, 1, 20, 10, 0, 17, 11, 10]
    phase5 = [0, 10, 6, 10, 14, -65, 2, 65, -32, -20, -1, 20, -40, -1, 14, 13, 10]
    phase6 = [0, 10, 6, 10, 14, -65, 0, 65, -20, -20, -1, 20, 18, -1, -32, 11, 12]
    phase7 = [0, 10, -12, 10, -7, -65, -22, 65, -7, -20, -10, 20, -1, -17, 0, -10, -11]
    phase8 = [0, -10, -14, -10, -6, -65, 17, 65, 0, -20, 40, 20, 1, -24, 1, -10, -11]
    phase9 = [0, 0, -10, 0, -6, -65, -2, 65, 0, -20, -7, 20, 1, 5, 0, -12, -11]
    phase10 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    motion_sequence = [
        (phase1, 30),
        (phase2, 15),
        (phase3, 15),
        (phase4, 20),
        (phase5, 15),
        (phase6, 15),
        (phase7, 20),
        (phase8, 15),
        (phase9, 20),
        (phase10, 30),
    ]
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
