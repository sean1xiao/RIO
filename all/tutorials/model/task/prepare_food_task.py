import math
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLOWorld

from pr2.envs.env import Env
from pr2.models.llm.llm_interface import LLMInterface
from pr2.motion_generator import ActionName, action_register
from pr2.pathcfg import DataPath
from pr2.robot.robot import Robot
from pr2.utils import normalize_angle, quaternion_to_yaw

ACTION_DATABASE = action_register.action_database


class FoodPrepareTask:
    """
    In this task, Aelos is required to infer the user's cooking request,
    identify the necessary ingredients from user input, and pick up the relevant
    food items. These items are then placed on the cutting board for preparation.

    Key Features:
    - **User Input Inference**: Aelos uses the provided natural language input
      to determine which ingredients are needed for the recipe.
    - **Vision-based Interaction**: The task relies entirely on visual data
      (RGB images from the camera) for object detection.
    - **Motion Integration**: Automatically adjusts the robot's position and
        orientation until it reaches the target.

    """

    def __init__(self, env: Env, model_controlled_robot_id):
        self._env = env
        self._yolo_model = YOLOWorld(f"{DataPath.yolo}/pretrained_kitchen_model.pt")
        self._yolo_model.set_classes(
            ["table", "wine", "cabbage", "apple", "milk", "eggplant"]
        )
        self._robots: Robot = env.get_robot()
        self._model_controlled_robot_id = model_controlled_robot_id
        self._has_light_on = False
        self._waitting_for_dish = False
        self._dish_name = None
        self._pick_place_target = None
        self._task_done = False

    def execute_strategy(
        self, llm_interface: LLMInterface, user_input: str, obs: Optional[np.ndarray]
    ) -> bool:
        if obs is None:
            return False
        if self._task_done:
            if user_input is not None:
                llm_interface.print_to_console(
                    "抱歉, 任务已结束, 当前不再接受输入",
                    robot_id=self._model_controlled_robot_id,
                )
            return False
        is_on = self._robots.get_led().get_light_status(
            [self._model_controlled_robot_id]
        )
        # ask the user when the light turns on
        if is_on and not self._has_light_on:
            llm_interface.print_to_console(
                "你要吃什么菜?", robot_id=self._model_controlled_robot_id
            )
            self._waitting_for_dish = True
            self._has_light_on = True
            return False

        if self._waitting_for_dish and user_input is not None:
            question = f'"{user_input}"中是否包含了某个菜品的名称?'
            has_dish_name = llm_interface.respond_boolean_question(question)
            if has_dish_name:
                question = f"从以下输入中提取一个菜品名称, 直接输出菜名, 不要输出其他任何信息:\n{user_input}"
                self._dish_name = llm_interface.respond_via_text(question)
                self._waitting_for_dish = False
            else:
                llm_interface.print_to_console(
                    "抱歉, 我无法理解输入, 请换个菜品名称",
                    robot_id=self._model_controlled_robot_id,
                )
                return False

        if self._dish_name is not None:
            candidate_food = self.get_candidate_food(llm_interface, obs)
            success, food = self.select_food(
                llm_interface, self._dish_name, candidate_food
            )
            if not success:
                llm_interface.print_to_console(
                    "我要做{self._dish_name}, 但发现无法找到需要的材料, 请换一道菜",
                    robot_id=self._model_controlled_robot_id,
                )
                self._waitting_for_dish = True
            else:
                self._pick_place_target = food
                llm_interface.print_to_console(
                    f"为了做{self._dish_name}, 我会把{self._pick_place_target}放到旁边的备菜区",
                    robot_id=self._model_controlled_robot_id,
                )
                self._execute = True
            self._dish_name = None
            return False

        if self._pick_place_target is not None:
            if self._pick_place_target in {"cabbage", "eggplant"}:
                target_food = f"{self._pick_place_target}_01"
                # Step 1: move to the target food and pick it up
                if not self.move_robot_to_target(
                    target_food, 0.3, 0.18, pick_flag=False
                ):
                    print("Robot failed to pick target food.")
                    self._task_done = True
                    return False

                # Step 2 : move to the preparation area and release the target food
                if not self.move_robot_to_target(
                    target_food, 0.3, 0.15, pick_flag=True
                ):
                    print("Robot failed to release target food.")
                    self._task_done = True
                    return False

                self._task_done = True
                llm_interface.print_to_console(
                    "到达目的地, 任务结束",
                    robot_id=self._model_controlled_robot_id,
                )
                return True

            llm_interface.print_to_console(
                f"抱歉, 场景里没有{self._pick_place_target}",
                robot_id=self._model_controlled_robot_id,
            )
            self._task_done = True

        if user_input is not None:
            if not self._has_light_on:
                llm_interface.print_to_console(
                    "如果需要我帮助做菜, 请先靠近我",
                    robot_id=self._model_controlled_robot_id,
                )
            else:
                llm_interface.print_to_console(
                    "抱歉, 我无法处理当前的输入",
                    robot_id=self._model_controlled_robot_id,
                )
        return False

    def get_candidate_food(
        self, llm_interface: LLMInterface, obs: np.ndarray
    ) -> set[str]:
        """
        Identify candidate food items from the observed environment.

        Args:
            llm_interface (LLMInterface): An interface to a language model for
            processing and selecting items.
            obs (np.ndarray): The RGB observation from the environment.

        Returns:
            set[str]: A set of detected items identified as potential food.
        """
        detected = self.get_detected_from_obs(obs)
        question = "挑选条件:是食物"
        selected = llm_interface.respond_from_candidates(question, set(detected))
        return selected

    def select_food(
        self, llm_interface: LLMInterface, dish_name: str, candidate_food: set[str]
    ):
        """
        Select food items suitable for preparing a specific dish.

        Args:
            llm_interface (LLMInterface): An interface to a language model for
            processing and selecting items.
            dish_name (str): The name of the dish being prepared.
            candidate_food (set[str]): A set of candidate food items to choose from.

        Returns:
            tuple: A tuple containing:
                - bool: True if a suitable food item were selected, False otherwise.
                - str: A selected food item.
        """
        question = f"选出做{dish_name}这道菜最主要的原料"
        options = list(candidate_food)
        options.append("以上都不是这道菜的主要原料")
        selected = llm_interface.respond_multiple_choice_question(question, options)
        if selected in {-1, len(options) - 1}:
            return False, None
        return True, options[selected]

    def move_robot_to_target(
        self, target: str, e_angular: float, e_position: float, pick_flag: bool
    ) -> bool:
        """
        Moves the robot to a specified target area or pose in a 2D plane.

        The method continuously adjusts the robot's position and orientation until it reaches
        the target.

        Args:
            target (str): The target to move towards. Options are "cabbage_01" or "eggplant_01".
            e_angular (float): The allowable angular error tolerance (in radians).
            e_position (float): The allowable position error tolerance.
            pick_flag (bool): the flag to indicate whether the robot already picked the food or not.

        Returns:
            bool: Returns `True` if the robot successfully reaches the target area,
            or `False` if the simulation is stopped before reaching the destination.
        """
        # only control the robot for food preparation
        robot_id = self._model_controlled_robot_id
        reached_target = False
        action_todo = np.zeros((self._env.num_robots, self._env.num_actions))

        # define actions for different targets
        left_turn = (
            ActionName.BOX_LEFT_TURN_1S if pick_flag else ActionName.LEFT_TURN_1S
        )
        right_turn = (
            ActionName.BOX_RIGHT_TURN_1S if pick_flag else ActionName.RIGHT_TURN_1S
        )
        forward = ActionName.BOX_FORWARD_1S if pick_flag else ActionName.FORWARD_1_STEP
        pick_or_release = ActionName.RELEASE if pick_flag else ActionName.PICK

        # Get the target object's position
        target_object = self._env.get_object_by_id(target)
        x_t, y_t, _ = target_object.get_world_pose()[0]

        if pick_flag:
            # when pick_flag is True, the robot will move back and turn firstly, then move to the release area (plate_02)
            action_list = (
                self._get_motions(ActionName.BOX_BACK_2S)
                + self._get_motions(ActionName.BOX_LEFT_TURN_1S) * 15
                + self._get_motions(ActionName.BOX_FORWARD_1S) * 7
            )
            for action in action_list:
                # If simulation is stopped, then exit.
                # Important: Please do not remove this line.
                if self._env.is_stopped:
                    break
                action_todo[robot_id, :] = action
                self._env.step(action_todo)
            target_object = self._env.get_object_by_id("plate_02")
            x_t, y_t, _ = target_object.get_world_pose()[0]

        while not reached_target:
            # If simulation is stopped, then exit.
            # Important: Please do not remove this line.
            if self._env.is_stopped:
                break

            # Get the robot's current position and orientation
            robot_position, robot_orientation = self._robots.get_root_poses_w(
                [robot_id]
            )
            x_r, y_r, _ = robot_position[0]
            theta_r = quaternion_to_yaw(robot_orientation)

            theta_target = math.atan2(y_t - y_r, x_t - x_r)
            distance = math.sqrt((x_t - x_r) ** 2 + (y_t - y_r) ** 2)

            angular_error = normalize_angle(theta_target - theta_r)

            # Check if the robot has reached the target area
            if distance <= e_position:
                print(f"Robot_{robot_id} has reached the target area!")
                action_list = self._get_motions(pick_or_release)
                if not pick_flag:
                    for action in action_list:
                        action_todo[robot_id, :] = action
                        self._env.step(action_todo)
                    self.pick_food(target)
                else:
                    self.release_food(target)
                    for action in action_list:
                        action_todo[robot_id, :] = action
                        self._env.step(action_todo)
                reached_target = True
                break

            # Adjust robot direction based on angular error
            if abs(angular_error) > e_angular:
                if angular_error > 0:
                    action_list = self._get_motions(left_turn)
                    print(f"Robot_{robot_id} turn left")
                else:
                    action_list = self._get_motions(right_turn)
                    print(f"Robot_{robot_id} turn right")
            else:
                print(f"Robot_{robot_id} moving forward to the target area")
                action_list = self._get_motions(forward)

            # Execute actions
            for action in action_list:
                action_todo[robot_id, :] = action
                self._env.step(action_todo)

        return reached_target

    def pick_food(self, target_food_id) -> bool:
        """
        Pick a food object specified by its ID.

        Args:
            target_food_id (str): The ID of the food object to be picked.

        Returns:
            bool: True if the food object was successfully picked, False otherwise.
        """
        target = self._env.get_object_by_id(target_food_id)
        return self._robots.pick(target, robot_id=self._model_controlled_robot_id)

    def release_food(self, target_food_id) -> bool:
        """
        Release a food object specified by its ID.

        Args:
            target_food_id (str): The ID of the food object to be released.

        Returns:
            bool: True if the food object was successfully released, False otherwise.
        """
        target = self._env.get_object_by_id(target_food_id)
        return self._robots.release(target)

    def get_detected_from_obs(self, rgb: np.ndarray) -> List[str]:
        """
        Detect objects in an RGB image using a YOLO model.

        Args:
            rgb (np.ndarray): The input image in RGB format.

        Returns:
            list: A list of class names for the detected objects.
        """
        # Run inference on a rgb image
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self._yolo_model.predict(bgr)
        classes = result[0].boxes.cls
        class_names = [self._yolo_model.names[int(cls)] for cls in classes]
        return class_names

    def _get_motions(self, action_name: str) -> Optional[np.ndarray]:
        """
        Retrieves the motion sequence associated with the given action name.

        Args:
            action_name (str): Name of the action.

        Returns:
            Optional[np.ndarray]: The motion sequence, or None if the action does not exist.
        """
        action = action_register.action_database.get(action_name)
        return action.motion_sequence if action else None
