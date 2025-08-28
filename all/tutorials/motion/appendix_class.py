import numpy as np


class MotionGenerator:
    """
    This is the version of MotionGenerator only for tutorials to guide users
    to develop this class step by step.

    Please refer to pr2.motion_generator.MotionGenerator for the complete version.
    """

    def __init__(self, initial_positions, motion_sequence):
        self.initial_positions = initial_positions
        self.motion_sequence = motion_sequence
        self.full_trajectory = []

        self.motor_offset = np.array(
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
        self.joint_initial = np.array(self.initial_positions)
        self.full_trajectory.append(
            self.joint_initial * np.pi / 180
        )  # Store the initial position

        # Iterate through the motion sequence
        for target_pos, speed in self.motion_sequence:
            # Generate a continuous trajectory from the initial positions to the target positions
            trajectory = self.interpolate_trajectory(
                self.joint_initial, target_pos, int(speed) + 1
            )

            # Append the trajectory to the full trajectory
            for positions in zip(*trajectory, strict=False):
                # convert to radians
                joint_pos = np.array(positions) * np.pi / 180
                self.full_trajectory.append(joint_pos)  # Store each step

            # Update the initial positions to the last target positions
            self.joint_initial = target_pos

    def get_full_trajectory(self):
        """
        Returns the full trajectory as a list of all intermediate positions.
        """
        return self.full_trajectory

    def save_motion_to_file(self, filename):
        """
        Save the motion to a file for hardware execution
        """
        output_content = (
            "RIGIDA,65,75,80,75,65\n"
            "RIGIDB,65,75,80,75,65\n"
            "RIGIDC,30,30,30\n"
            "RIGIDD,30,30,30\n"
            "RIGIDE,0,0,0\n"
            "RIGEND\n"
        )
        # set the speed for the initial position
        output_content += "SPEED 30\n"
        output_content += self.convert_servo_positions(self.initial_positions) + "\n"
        # set the speed for the motion sequence
        for i, motion in enumerate(self.motion_sequence):
            target_pos = motion[0]
            num_pt = motion[1]
            if i == 0:
                max_joint_diff = np.max(
                    np.abs(np.array(target_pos) - np.array(self.initial_positions))
                )
            else:
                max_joint_diff = np.max(
                    np.abs(
                        np.array(target_pos) - np.array(self.motion_sequence[i - 1][0])
                    )
                )
            # calculate the speed based on the maximum joint difference
            speed = 10 + int(90 * 10 * max_joint_diff / (150 * num_pt))
            output_content += f"SPEED {speed}\n"
            output_content += self.convert_servo_positions(target_pos) + "\n"
            output_content += "WAIT\n"

        with open(filename, "w", encoding="utf-8") as file:
            file.write(output_content)

        print(f"Motion sequence has been saved to '{filename}'")

    def convert_servo_positions(self, values):
        """
        Convert the motion target positions to hardware commands
        """
        joint_values = values + self.motor_offset

        # define the mapping between joints and servo IDs
        motor_servos = {
            "MOTORA": [16, 14, 11, 7, 3],
            "MOTORB": [17, 15, 13, 9, 5],
            "MOTORC": [2, 6, 10],
            "MOTORD": [4, 8, 12],
            "MOTORE": [1, 0, 0],  # 0 is a placeholder for the missing servo
        }

        # The set of servo IDs that need to be converted by subtracting 200
        conversion_servos = {3, 11, 14, 12, 8, 4, 9, 17}

        output_lines = []
        for motor, servos in motor_servos.items():
            motor_values = []
            for servo_id in servos:
                index = servo_id - 1  # index starts from 0
                value = joint_values[index]
                # check if substracting 200 is needed
                if servo_id in conversion_servos:
                    value = 200 - value
                # check if the servo ID is missing
                if servo_id == 0:
                    value = 0
                motor_values.append(value)
            # create the string
            line = motor + "," + ",".join(str(v) for v in motor_values)
            output_lines.append(line)

        return "\n".join(output_lines)
