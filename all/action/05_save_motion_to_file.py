import pr2
from pr2.envs import Env
from tutorials.motion.appendix_class import MotionGenerator

"""
This tutorial demonstrates how to save the waving hand motion into
a script that the hardware can execute.

- The motion has to be converted using the hardware joint order and offsets.

- The module is integrated into the motion generator class in the appendix_class.py

- Be ware that pr2 also has a complete version of motion generator in the pr2/motion_generator/motion_generator.py
  you can replace "from tutorials.motion.appendix_class import MotionGenerator" with
  "from pr2.motion_generator.motion_generator import MotionGenerator"
  And remember to change the line 55 to
  "wave_motion = MotionGenerator(initial_positions, motion_sequence, motion_type='sim')"
  to define the motion data is directly from the PR2 simulation.

"""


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
    # save the motion to a file for hardware execution
    wave_motion.save_motion_to_file("tutorials/motion/appendix_wave_motion.src")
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
