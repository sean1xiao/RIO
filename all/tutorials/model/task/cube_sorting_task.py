from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLOWorld

from pr2.motion_generator import action_register
from pr2.motion_generator.action import ActionName
from pr2.pathcfg import DataPath


class CubeSortingTask:
    def __init__(self, env) -> None:
        """
        Initializes the CubeSortingTask with the given environment.

        Args:
            env: The pr2 environment that provides access to robots
                 and actions.
        """
        self.env = env
        self.robots = env.get_robot()
        # Load the pretrained yolo model
        self.my_model = YOLOWorld(f"{DataPath.yolo}/pretrained_pickplace_model.pt")
        # Optimized yolo model to detect only the classes defined
        self.my_model.set_classes(
            [
                "transfer_section",
                "red_section",
                "blue_section",
                "red_cube",
                "green_cube",
                "aelos",
            ]
        )

    def move_robot_backward(self, robot_id: int) -> bool:
        """
        Moves the specified robot backward using a predefined action sequence.

        Args:
            robot_id (int): The ID of the robot to move backward.

        Returns:
            bool: True if the robot completed the movement successfully;
                  False if the simulation was stopped during execution.
        """
        backward = self.get_motions(ActionName.BACK_2_STEP) * 2
        return self._execute_motion_sequence(robot_id, backward)

    def move_robot_to_target_section(
        self,
        robot_id: int,
        e_center_x: float,
        e_center_y: float,
        target: Optional[str] = None,
    ) -> bool:
        """
        Guides the robot to a target section by aligning its position based on bounding box data.

        Args:
            robot_id (int): The ID of the robot to control.
            e_center_x (float): Tolerance for the bounding box center x-coordinate.
            e_center_y (float): Tolerance for the bounding box center y-coordinate.
            target (str, optional): The target section's class name (e.g., "transfer_section").

        Returns:
            bool: True if the robot successfully reaches the target section; False otherwise.
        """
        # expected_dims = {
        #     "transfer_section": (225, 100),
        #     None: (180, 100),
        # }
        # expected_width, expected_height = expected_dims.get(target, (180, 100))

        expected_center_x, expected_center_y = 320, 400

        max_turn_attempts = 36
        turn_attempts = 0
        reached_target = False

        while not reached_target:
            boundingbox_2d = self.get_target_bbx_from_obs(robot_id, target)

            if boundingbox_2d is None:
                if turn_attempts >= max_turn_attempts:
                    print(
                        f"Robot_{robot_id}: Target not found after {max_turn_attempts} attempts."
                    )
                    return reached_target

                print(
                    f"Robot_{robot_id}: Turning right to search for target (Attempt {turn_attempts + 1}/{max_turn_attempts})."
                )
                self._execute_motion_sequence(
                    robot_id, self.get_motions(ActionName.BOX_RIGHT_TURN_1S)
                )
                turn_attempts += 1
                continue

            turn_attempts = 0  # Reset attempts on detecting the target

            xmin, ymin, xmax, ymax = boundingbox_2d
            current_width = xmax - xmin
            current_height = ymax - ymin

            center_x = xmin + current_width / 2
            center_y = ymin + current_height / 2

            center_x_error = abs(center_x - expected_center_x)
            center_y_error = abs(center_y - expected_center_y)

            if center_y_error > e_center_y:
                if center_x_error > e_center_x:
                    motion_sequence = (
                        self.get_motions(ActionName.BOX_LEFT_TURN_1S)
                        if center_x < expected_center_x
                        else self.get_motions(ActionName.BOX_RIGHT_TURN_1S)
                    )
                else:
                    motion_sequence = self.get_motions(ActionName.BOX_FORWARD_1S)
                self._execute_motion_sequence(robot_id, motion_sequence)
            else:
                if not self.release():
                    raise ValueError(f"Robot_{robot_id} failed to release the cube.")
                self._execute_motion_sequence(
                    robot_id, self.get_motions(ActionName.PUT_CUBE_DOWN)
                )
                reached_target = True
                return reached_target
        return reached_target

    def move_robot_to_cube(
        self, robot_id: int, e_center_x: float, e_center_y: float
    ) -> bool:
        """
        Moves the robot to a cube by iteratively aligning its position using bounding box data.

        Args:
            robot_id (int): The ID of the robot to control.
            e_center_x (float): Tolerance for the bounding box center x-coordinate.
            e_center_y (float): Tolerance for the bounding box center y-coordinate.

        Returns:
            bool: True if the robot successfully grabs the cube; False otherwise.
        """
        # expected_width, expected_height = 60, 50
        expected_center_x, expected_center_y = 320, 415

        max_turn_attempts = 36
        turn_attempts = 0

        reached_cube = False
        while not reached_cube:
            boundingbox_2d = self.get_target_bbx_from_obs(robot_id, "cube")

            if boundingbox_2d is None:
                if turn_attempts >= max_turn_attempts:
                    print(
                        f"Robot_{robot_id}: Cube not found after {max_turn_attempts} attempts."
                    )
                    return reached_cube

                print(
                    f"Robot_{robot_id}: Turning right to search for cube (Attempt {turn_attempts + 1}/{max_turn_attempts})."
                )
                self._execute_motion_sequence(
                    robot_id, self.get_motions(ActionName.RIGHT_TURN_1S)
                )
                turn_attempts += 1
                continue

            turn_attempts = 0  # Reset attempts on detecting the cube

            xmin, ymin, xmax, ymax = boundingbox_2d
            current_width = xmax - xmin
            current_height = ymax - ymin
            center_x = xmin + current_width / 2
            center_y = ymin + current_height / 2

            center_x_error = abs(center_x - expected_center_x)
            center_y_error = abs(center_y - expected_center_y)

            if center_y_error > e_center_y:
                if center_x_error > e_center_x:
                    motion_sequence = (
                        self.get_motions(ActionName.LEFT_TURN_1S)
                        if center_x < expected_center_x
                        else self.get_motions(ActionName.RIGHT_TURN_1S)
                    )
                else:
                    motion_sequence = self.get_motions(ActionName.FORWARD_1_STEP)
                self._execute_motion_sequence(robot_id, motion_sequence)
            else:
                self._execute_motion_sequence(
                    robot_id, self.get_motions(ActionName.GRAB_CUBE)
                )
                if not self.pick(robot_id):
                    raise ValueError(f"Robot_{robot_id} failed to pick the cube.")
                reached_cube = True
                return reached_cube

        return reached_cube

    def get_target_bbx_from_obs(
        self, robot_id: int, obj_to_detect: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Extracts the bounding box coordinates for the specified object from the robot's observations.

        Args:
            robot_id (int): The ID of the robot.
            obj_to_detect (str): The class name of the object to detect (e.g., "cube").

        Returns:
            Optional[Tuple[float, float, float, float]]: Bounding box coordinates (x_min, y_min, x_max, y_max), or None if not found.
        """
        rgb = self.robots.get_obs("rgb", robot_id)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self.my_model.predict(bgr)

        for box, score, class_name in zip(
            result[0].boxes.xyxy,
            result[0].boxes.conf,
            result[0].boxes.cls,
            strict=False,
        ):
            if obj_to_detect.lower() in self.my_model.names[int(class_name)].lower():
                print(
                    f"Detected {self.my_model.names[int(class_name)]}: Score {score:.2f}, Box {box}"
                )
                return box

        print(f"No object matching '{obj_to_detect}' found.")
        return None

    def get_cube_color(self, robot_id: int, obj_to_detect: str) -> Optional[str]:
        """
        Identifies the color of a cube based on its class name detected by the robot's camera.

        Args:
            robot_id (int): The ID of the robot.
            obj_to_detect (str): The keyword to match in detected object classes (e.g., "cube").

        Returns:
            Optional[str]: The color prefix extracted from the class name, or None if not detected.
        """
        rgb = self.robots.get_obs("rgb", robot_id)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self.my_model.predict(bgr)

        for class_name in [
            self.my_model.names[int(cls)] for cls in result[0].boxes.cls
        ]:
            if obj_to_detect.lower() in class_name.lower():
                return class_name.split(obj_to_detect)[0].strip("_")

        print(f"No object matching '{obj_to_detect}' found.")
        return None

    def get_motions(self, action_name: str) -> Optional[np.ndarray]:
        """
        Retrieves the motion sequence associated with the given action name.

        Args:
            action_name (str): Name of the action.

        Returns:
            Optional[np.ndarray]: The motion sequence, or None if the action does not exist.
        """
        action = action_register.action_database.get(action_name)
        return action.motion_sequence if action else None

    def pick(self, robot_id: int, pick_threshold: float = 0.3) -> bool:
        """
        Commands the robot to pick up the cube in this Task.

        Args:
            robot_id (int): The ID of the robot performing the action.
            pick_threshold (float): The confidence threshold for picking.

        Returns:
            bool: True if the pick action succeeds; False otherwise.
        """
        target_object = self.env.get_object_by_id("cube")
        return self.robots.pick(
            obj=target_object, threshold=pick_threshold, robot_id=robot_id
        )

    def release(self) -> bool:
        """
        Commands the robot to releases the cube currently held by the robot.

        Returns:
            bool: True if the release action is successful, False otherwise.
        """
        target_object = self.env.get_object_by_id("cube")
        return self.robots.release(obj=target_object)

    def _execute_motion_sequence(self, robot_id: int, motion_sequence: deque) -> bool:
        """
        Executes a sequence of motions for the specified robot.

        Args:
            robot_id (int): The ID of the robot executing the motions.
            motion_sequence (collections.deque): A sequence of motion commands to execute.

        Returns:
            bool: True if the entire motion sequence is successfully completed;
                False if the process is interrupted (e.g., the environment stops).
        """
        action_todo = np.zeros((self.env.num_robots, self.env.num_actions))
        while motion_sequence:
            action = motion_sequence.popleft()
            if self.env.is_stopped:
                return False
            action_todo[robot_id, :] = action
            self.env.step(action_todo)
        return True
