import cv2
import numpy as np
from ultralytics import YOLOWorld

from pr2.envs.env import Env
from pr2.llm_client import LLM
from pr2.models.llm.llm_interface import LLMInterface
from pr2.motion_generator import ActionName, action_register
from pr2.pathcfg import DataPath
from pr2.robot.robot import Robot

ACTION_DATABASE = action_register.action_database


class CooperationTask:
    """
    In this task, Aelos is required to infer the user's cooking request,
    identify the necessary ingredients from user input, and pick up the relevant
    food items. These items are then placed on the cutting board for preparation.

    Key Features:
    - **User Input Inference**: Aelos uses the provided natural language input
      to determine which ingredients are needed for the recipe.
    - **LLM-guided Interaction**: The task relies entirely on user's language inputs, visual data
      (RGB images from the camera) and LLM for object localization and navigation.

    """

    def __init__(self, env: Env, model_controlled_robot_id):
        self._env = env
        self._yolo_model = YOLOWorld(f"{DataPath.yolo}/pretrained_kitchen_model.pt")
        self._yolo_model.set_classes(
            ["table", "wine", "cabbage", "apple", "milk", "eggplant"]
        )
        self._robots: Robot = env.get_robot()
        self._model_controlled_robot_id = model_controlled_robot_id
        self._pick_target = None
        self._default_action = None
        self._waiting_for_pick_check = False
        self._task_done = False
        # Refer to tutorials/llm/04 for obtaining such knowledge.
        self._knowledges = {
            "wine": "这是一瓶红酒, 属于饮料类别, 可以喝。",
            "milk": "这是一盒牛奶, 属于饮料类别, 可以喝。",
            "table": "这是一个矩形的桌子, 它属于家具类别。",
        }
        self._cnt = 0
        self._move_threshold = 5
        self._waiting_for_move_check = False

    def strategy(self, llm_interface: LLMInterface, user_input: str, obs: np.ndarray):
        if self._task_done:
            if user_input is not None:
                llm_interface.print_to_console("抱歉, 任务已结束, 当前不再接受输入")
            return None

        can_do_pick = True
        if self._waiting_for_pick_check:
            self._waiting_for_move_check = False
            if user_input is None:
                return None
            do_pick = llm_interface.respond_boolean_question(
                f"""用户输入表达了'是'/'对'或者同意做**拿取**动作?
用户输入: {user_input}"""
            )
            if do_pick:
                llm_interface.print_to_console(
                    f'用户说"{user_input}", 根据我的思考, 我认为用户输入表达了是/对或者同意做**拿取**动作',
                    highlight=False,
                )
                llm_interface.print_to_console(f"我将尝试执行最后的指令--拿取{self._pick_target}")
                self._task_done = True
                return ACTION_DATABASE[ActionName.PICK], f"{self._pick_target}_01"
            llm_interface.print_to_console(
                f'用户说"{user_input}", 根据我的思考, 我不认为用户输入表达了是/对或者同意做**拿取**动作',
                highlight=False,
            )
            can_do_pick = False
            llm_interface.print_to_console("听起来现在还不是拿取的时候, 如果有明确移动指示, 请告知我")
            self._waiting_for_pick_check = False

        if self._waiting_for_move_check:
            if user_input is None:
                return None
            self._waiting_for_move_check = False
            do_move = llm_interface.respond_boolean_question(
                f"""用户输入表达要继续移动?
用户输入: {user_input}"""
            )
            if not do_move:
                llm_interface.print_to_console(
                    f'用户说"{user_input}", 根据我的思考, 我不认为用户输入表达要继续移动',
                    highlight=False,
                )
                self._default_action = None
                llm_interface.print_to_console(
                    f"是否可以在这个位置执行最后的指令--拿取{self._pick_target}?"
                )
                self._waiting_for_pick_check = True
            else:
                llm_interface.print_to_console(
                    f'用户说"{user_input}", 根据我的思考, 我认为用户输入表达要继续移动',
                    highlight=False,
                )
                llm_interface.print_to_console("我会继续")
            return None

        # If there is to target to pick, generate a task with user_input
        if (self._pick_target is None) and user_input is not None:
            success, target = self._generate_pick_task(llm_interface, user_input)
            if not success:
                llm_interface.print_to_console(
                    "抱歉, 这里可能没有帮得上你的物体, 有其他需要吗?",
                    robot_id=self._model_controlled_robot_id,
                )
            else:
                llm_interface.print_to_console(
                    f'用户说"{user_input}", 根据我的思考, 我认为用户输入可以通过拿{target}满足',
                    highlight=False,
                )
                self._pick_target = target
                llm_interface.print_to_console(
                    f"我们去拿{target}, 我会尝试找到它, 你也可以直接命令我怎样移动或者让我停下来"
                )
        # handle user_input
        elif user_input is not None:
            # check if user proposes an explicit action
            has_command, action = self._check_default_action(llm_interface, user_input)
            if has_command:
                # check if user stops current navigation
                if can_do_pick and (action is None) and not self._default_action:
                    llm_interface.print_to_console(
                        f"是否可以在这个位置执行最后的指令--拿取{self._pick_target}?"
                    )
                    self._waiting_for_pick_check = True
                    return None
                if action != self._default_action:
                    if action is not None:
                        self._default_action = action
                        llm_interface.print_to_console(
                            f"我将持续重复{self._default_action.description}, 达到你要求时请告诉我停下来"
                        )
                    elif self._default_action is not None:
                        self._default_action = None
                        llm_interface.print_to_console("收到, 重新规划")
                        return None

        self._cnt += 1
        if self._cnt == self._move_threshold:
            self._waiting_for_move_check = True
            llm_interface.print_to_console("我要继续这样移动吗?")
            self._cnt = 0
            return None

        if self._default_action is not None:
            return self._default_action, None
        if self._pick_target is not None:
            final_check, has_command, action = self.navigate(
                llm_interface, obs, can_do_pick
            )
            if final_check:
                llm_interface.print_to_console(
                    f"是否可以在这个位置执行最后的指令--拿取{self._pick_target}?"
                )
                self._waiting_for_pick_check = True
            elif has_command:
                return action, None

        self._cnt -= 1

        return None

    def _generate_pick_task(self, llm_interface, user_input):
        total_objects = list(self._knowledges.keys())
        descriptions = [f"{k}: {self._knowledges[k]}" for k in total_objects]
        question = f"""用户说{user_input}, 根据用户输入, 选出对用户最有帮助的物体拿给用户.
用户输入: {user_input}"""
        target_idx = llm_interface.respond_multiple_choice_question(
            question, descriptions
        )
        if target_idx == -1:
            return False, None
        return True, total_objects[target_idx]

    def _check_default_action(self, llm_interface, user_input):
        question = f"""分析用户输入中是否有对应的移动要求?
用户输入: {user_input}"""
        options = [
            "用户要求向前走",
            "用户要求向左转",
            "用户要求向右转",
            "用户要求向后走",
            "用户要求不是以上动作, 要求停下来或是没有动作要求",
        ]
        idx = llm_interface.respond_multiple_choice_question(question, options)
        if idx in {0, 1, 2, 3}:
            llm_interface.print_to_console(
                f'用户说"{user_input}", 根据我的思考, 我认为{options[idx]}',
                highlight=False,
            )
        match idx:
            case 0:
                return True, ACTION_DATABASE[ActionName.FORWARD_1_STEP]
            case 1:
                return True, ACTION_DATABASE[ActionName.LEFT_TURN_1S]
            case 2:
                return True, ACTION_DATABASE[ActionName.RIGHT_TURN_1S]
            case 3:
                return True, ACTION_DATABASE[ActionName.BACK_2_STEP]
            case _:
                pass
        question = f"""分析用户输入, 判断用户是否明确要求停下当前的动作
用户输入: {user_input}"""
        cancel = llm_interface.respond_boolean_question(question)
        if cancel:
            llm_interface.print_to_console(
                f'用户说"{user_input}", 根据我的思考, 我认为用户输入明确要求停下当前的动作"',
                highlight=False,
            )
        else:
            llm_interface.print_to_console(
                f'用户说"{user_input}", 根据我的思考, 我不认为用户输入明确要求停下当前的动作"',
                highlight=False,
            )
        if cancel:
            return True, None
        return False, None

    def navigate(self, llm_interface, obs, can_do_pick):
        """
        Navigates the robot to the target object using visual observation.

        Args:
            llm_interface (LLMInterface): Interface for interacting with the LLM.
            obs (np.ndarray): Current rgba observations relevant to decision-making.

        Returns:
            tuple (bool, bool, Optional[Action]): A tuple of three boolean values indicating
                whether the task is done,
                whether the action is valid,
                and the action to be taken.
        """
        target_object = self._pick_target
        _, encoded_obs = LLM.process_image(obs, with_base64_png=True)

        question = f"你能看到{target_object}吗?"
        can_see = llm_interface.respond_boolean_question(
            question, encoded_image=encoded_obs
        )
        if not can_see:
            llm_interface.print_to_console("我没发现目标, 我会尝试向左转直到发现它")
            return False, True, ACTION_DATABASE[ActionName.LEFT_TURN_1S]

        if can_do_pick:
            question = f"你能看到和{target_object}接触的地面吗?"
            can_see = llm_interface.respond_boolean_question(
                question, encoded_image=encoded_obs
            )
            if not can_see:
                return True, False, None

        width = obs.shape[1]
        middle_obs = obs[:, width // 3 : 2 * width // 3]
        _, middle_obs = LLM.process_image(middle_obs, with_base64_png=True)
        question = f"你能看到{target_object}吗?"
        front = llm_interface.respond_boolean_question(
            question, encoded_image=middle_obs
        )
        if front:
            llm_interface.print_to_console(f"我看到{target_object}在我的正前方,我即将向前一步")
            action = ACTION_DATABASE[ActionName.FORWARD_1_STEP]
        else:
            _, left_obs = LLM.process_image(
                obs[:, 0 : width // 3], with_base64_png=True
            )
            question = f"你能看到{target_object}吗?"
            left = llm_interface.respond_boolean_question(
                question, encoded_image=left_obs
            )
            if left:
                llm_interface.print_to_console(f"我看到{target_object}在我的左方,我即将向左一步")
                action = ACTION_DATABASE[ActionName.LEFT_TURN_1S]
            else:
                llm_interface.print_to_console(f"我看到{target_object}在我的右方,我即将向右一步")
                action = ACTION_DATABASE[ActionName.RIGHT_TURN_1S]

        return False, True, action

    def get_detected_from_obs(self, rgb: np.ndarray):
        # Run inference on a list of images
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self._yolo_model.predict(bgr)
        classes = result[0].boxes.cls
        class_names = [self._yolo_model.names[int(cls)] for cls in classes]
        return class_names
