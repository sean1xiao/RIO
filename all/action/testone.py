import numpy as np
import pr2
from pr2.envs import Env
from pr2.pathcfg import DataPath, load_config
from pr2.object import UsdObjectConfig
from pr2.motion_generator.keyboardinput import KeyboardCmd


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


def add_objects_to_env(env):
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(0.34, 0.56, 0.22),
        orient=(0.70241, 0.71177, 0, 0),
        mass=0.01,
    )

    plate = UsdObjectConfig(
        object_id="plate_01",
        file_path="dinner_ware/plate.usd",
        semantic_label="plate",
        position=(0.34, 0.55, 0.2),
        mass=0.01,
    )
    
    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(0.34, 0.6, 0),
        mass=0.01,
    )
    bed = UsdObjectConfig(
        object_id="bed_01",
        file_path="bed/bed.usd",
        semantic_label="bed",
        position=(6, 0.9, 0),
        mass=0.01,
    )
    objects = [apple, plate, table, bed]
    for item in objects:
        env.add_obj_from_usd(item)


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "challenge"
    default_env_cfg["scene"]["file_name"] = "challenge_scene.usd"

    env = Env(default_env_cfg)
    add_objects_to_env(env)

    # Initialize the robot
    env.load_robot()
    env.reset()

    # Initialize keyboard input
    kb_input = KeyboardCmd(env, (0, 0, 0), (1, 0, 0, 0))
    kb_input.initialize()
    action = np.zeros((env.num_robots, env.num_actions))

    # Initialize hand waving motion
    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    
    # Define the hand waving motion sequences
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
    wave_action_lst = wave_motion.get_full_trajectory()

    # Main simulation loop
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        if env.is_stopped:
            break

        # Check for keyboard input
        kb_input.get_keyboard_cmd()
        action_cmd = kb_input.action_cmd
        action_name, robot_id, motion_sequence = (
            action_cmd[0],
            action_cmd[1],
            action_cmd[2],
        )
        
        # Process keyboard commands if any
        if motion_sequence:
            action[robot_id, :] = motion_sequence.popleft()
            env.step(action)
        # Otherwise, perform hand waving motion
        elif wave_action_lst:
            action[0, :] = wave_action_lst.pop(0)
            env.step(action)
        else:
            env.step()

    # Close the application
    pr2.app.close()


if __name__ == "__main__":
    main()
