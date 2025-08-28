import random
import select
import sys
import threading
from collections import deque

import numpy as np
import torch

import pr2
from pr2.llm_client import LLM
from pr2.models import LLMInterface
from pr2.motion_generator.action import ActionName
from pr2.pathcfg import DataPath, load_config
from tutorials.model.appendix_env_setup import setup_cooperation_env
from tutorials.model.task.cooperation_task import CooperationTask

"""
Tutorial: Aelos Collaborates with User to Pick Object.

Overview:
In this task, Aelos utilizes the LLM and YOLO model to proactively pick up an object based on the user's
    request and will ask for assistance when necessary.

    1. The user types a command, such as "我渴了", "我想喝点什么", or "我想喝牛奶" or other similar requests.
    2. When Aelos receives the request, the model controls it to:
        1. Use the LLM to infer the user's request.
        2. Employ the YOLO model to locate the requested object.
        3. Execute predefined actions to navigate and pick up the object.
    3. Since the LLM has difficulty accurately measuring distances based solely on image input, it may require user guidance.
        - It will ask the user if it's time to pick up the object.
            The user can respond with "是" (Yes) or other commands like "继续向前" (Continue forward).
        - While Aelos is moving, the user can guide Aelos by typing commands such as "向左" (Turn left),
        "停" (Stop), or "继续向前" (Continue forward).

Learning Objective:
- Learn to process and interpret user commands for robot task execution.
- Understand how to integrate LLM and YOLO to enable autonomous decision-making and navigation.
- Develop a customized strategy to improve human-robot interaction and collaboration.

"""

ACTION_QUEUE = deque(maxlen=1)
# Example input
USER_INPUT_QUEUE = deque([])
OBS_QUEUE = deque(maxlen=1)


def handle_obs_and_input(exit_event, llm_interface: LLMInterface, strategy):
    """
    Handles user input and processes environment observations in real-time.

    This function:
    - Reads user input from the command line and appends it to the `USER_INPUT_QUEUE`.
    - Combines user input with the latest observation (if available) and passes them to a strategy.
    - Queues any action returned by the strategy for execution.

    Args:
        llm_interface (LLMInterface): The interface for interacting with the LLM.
    """

    while pr2.app.is_running and not exit_event.is_set():
        # Read input from the command line with a 0.1-second timeout
        if not sys.stdin.isatty():
            print("No input detected. Exiting...")
            exit_event.set()
            break

        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            buffer = sys.stdin.readline().strip()
            try:
                if len(buffer) > 0:
                    USER_INPUT_QUEUE.append(buffer)
            except KeyboardInterrupt:
                exit_event.set()
                break

        # Process only if observations is are available
        # Need to process if (1.there's no action) or (2. there are user inputs)
        user_input = None
        if OBS_QUEUE and (not ACTION_QUEUE or USER_INPUT_QUEUE):
            # Get the latest user input
            if USER_INPUT_QUEUE:
                user_input = USER_INPUT_QUEUE.popleft()
                if user_input == "/exit":
                    sys.exit(0)

            # Get the latest observation and encode it as needed
            obs = OBS_QUEUE.popleft()["rgb"]
            # Use the strategy to decide the response or action
            action = strategy(llm_interface, user_input, obs)
            if action is not None:
                ACTION_QUEUE.append(action)

        exit_event.wait(1)


def main():
    random_x = random.uniform(-0.3, -0.5)
    random_y = random.uniform(-0.3, -0.1)
    initial_pos = torch.zeros((1, 3))
    initial_pos[:, 0] = random_x
    initial_pos[:, 1] = random_y
    initial_pos[:, 2] = 0.21
    robot_start_position = initial_pos
    robot_start_orient = torch.tensor([[1, 0, 0, 0]])

    env = setup_cooperation_env(
        start_position=robot_start_position,
        start_orient=robot_start_orient,
    )
    robot_id = 0
    robot = env.get_robot()
    # Setup food prepare task
    task = CooperationTask(env, 0)
    prepare_food_strategy = task.strategy

    # Load model and set up the LLM interface
    model_config = load_config(f"{DataPath.llm}/default_model_cfg.yaml")
    model = LLM.from_config(model_config)
    llm_interface = LLMInterface(model, verbose=False)

    # Start the thread to handle user input and LLM interaction
    exit_event = threading.Event()
    handle_llm = threading.Thread(
        target=handle_obs_and_input,
        args=(exit_event, llm_interface, prepare_food_strategy),
    )
    handle_llm.start()

    action = np.zeros((env.num_robots, env.num_actions))

    while pr2.app.is_running and not exit_event.is_set():
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        if ACTION_QUEUE:
            actions, object_id = ACTION_QUEUE.popleft()
            motion_sequence = actions.motion_sequence
            if object_id is not None:
                target = env.get_object_by_id(object_id)
                if actions.name == ActionName.RELEASE:
                    robot.release(target)

            while motion_sequence:
                action[0, :] = motion_sequence.popleft()
                env.step(action)
            if object_id is not None:
                target = env.get_object_by_id(object_id)
                if actions.name == ActionName.PICK:
                    result = robot.pick(target, robot_id=robot_id)
                    if result:
                        print("!!! Picked up the object.")
                    else:
                        print("!!! Failed to pick up the object.")
                    print("Task ended, please close the window.")

        obs = env.step(action)
        rgb = robot.get_obs("rgb", robot_id)
        if rgb is not None:
            obs["rgb"] = rgb
            OBS_QUEUE.append(obs)

        env.step(action)

    exit_event.set()
    llm_interface.close()


if __name__ == "__main__":
    main()
    pr2.app.close()
