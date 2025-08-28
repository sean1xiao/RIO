import select
import sys
import threading
from collections import deque

import numpy as np

import pr2
from pr2.llm_client import LLM
from pr2.models import LLMInterface
from pr2.pathcfg import DataPath, load_config
from tutorials.model.llm.appendix_utils import setup_exmaple_env
from tutorials.model.llm.strategy import navigation_strategy

"""Tutorial: Vision-Based Navigation with LLMs in Aleos

This tutorial demonstrates how to leverage a Large Language Model (LLM) to
enable aleos to perform pure vision-based navigation tasks.

### Key Objectives
In this tutorial, students will:
1. Learn how to integrate an LLM for processing natural language commands and robot observations.
2. Understand how to generate appropriate actions for robot navigation based on camera data.
3. Customize navigation strategies for vision-based tasks.

### Overview of Components
1. **`handle_obs_and_input` function**:
   - Processes real-time observations from the PR2 environment.
   - For example, given the command "pick the wine," Aleos will use its camera to
   locate the wine and decide whether to turn left, turn right, or move forward.

2. **`navigation_strategy` function**:
   - Determines actions (e.g., movement or grabbing objects) based on the
    robot's RGB camera feed.
   - Students can extend or replace this strategy to implement their own
   vision-based decision-making logic.

3. **Queues for Interaction Management**:
   - **User Input Queue**: Stores natural language commands entered by the user.
   - **Observation Queue**: Buffers real-time robot/environment observations for processing.
   - **Action Queue**: Tracks actions to be executed, ensuring a smooth flow of navigation tasks.

"""

ACTION_QUEUE = deque(maxlen=1)
USER_INPUT_QUEUE = deque([])
OBS_QUEUE = deque(maxlen=1)
TARGET = "wine"
USER_INPUT_QUEUE.append(f"pick the {TARGET}")


def handle_obs_and_input(
    exit_event: threading.Event, llm_interface: LLMInterface, startegy
):
    """
    Handles user input and processes environment observations in real-time.

    This function:
    - Reads user input from the command line and appends it to the `USER_INPUT_QUEUE`.
    - Combines user input with the latest observation (if available) and passes them to a strategy.
    - Queues any action returned by the strategy for execution.

    Args:
        llm_interface (LLMInterface): The interface for interacting with the LLM.
    """
    user_input = None
    while pr2.app.is_running() and not exit_event.is_set():
        # Read input from the command line with a 0.1-second timeout
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            buffer = sys.stdin.readline().strip()
            try:
                if len(buffer) > 0:
                    USER_INPUT_QUEUE.append(buffer)
            except KeyboardInterrupt:
                exit_event.set()

        # Process only if observations is are available
        # Need to process if (1.there's no action) or (2. there are user inputs)
        if OBS_QUEUE and (not ACTION_QUEUE or USER_INPUT_QUEUE):
            # Get the latest user input
            if USER_INPUT_QUEUE:
                user_input = USER_INPUT_QUEUE.popleft()
                llm_interface.print_to_console(f"收到指令: {user_input}")
                if user_input == "/exit":
                    sys.exit(0)

            # Get the latest observation and encode it as needed
            obs = OBS_QUEUE.popleft()["rgba"]

            # Use the strategy to decide the response or action
            action, done = startegy(llm_interface, user_input, obs)
            ACTION_QUEUE.append([action, done])
            if done:
                llm_interface.print_to_console("我无法更靠近目标物体,导航结束,尝试抓取")

        exit_event.wait(1)


def main():
    # Initialize the environment
    env = setup_exmaple_env()
    # Load model and set up the LLM interface
    model_config = load_config(f"{DataPath.llm}/default_model_cfg.yaml")
    model = LLM.from_config(model_config)
    llm_interface = LLMInterface(model, verbose=False)

    # Start the thread to handle user input and LLM interaction
    exit_event = threading.Event()
    handle_llm = threading.Thread(
        target=handle_obs_and_input,
        args=(exit_event, llm_interface, navigation_strategy),
    )
    handle_llm.start()
    action = np.zeros((env.num_robots, env.num_actions))
    robot = env.get_robot()

    # Adjust camera parameters for this task
    cameras = robot.get_camera()
    for robot_id in range(env.num_robots):
        cameras.set_local_pose(
            robot_id,
            np.array([0.1, 0.0, 0.001]),
            np.array([0.55, 0.444, -0.444, -0.55]),
            "usd",
        )
        cameras.set_focal_length(robot_id, 1.0)
        cameras.set_clipping_range(robot_id, 0.001, 1000000)

    while pr2.app.is_running() and not exit_event.is_set():
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        # Execute actions from the action queue
        if ACTION_QUEUE:
            actions, done = ACTION_QUEUE.popleft()
            motion_sequence = actions.motion_sequence
            while motion_sequence:
                action = motion_sequence.popleft()
                env.step(action)
            if done:
                target = env.get_object_by_id(f"{TARGET}_01")
                robot.pick(target)
                llm_interface.print_to_console("抓取结束")
                # Exit the PR2
                while True:
                    env.step()
                break
        obs = env.step(action)
        rgba = robot.get_obs("rgba")
        if rgba is not None:
            obs["rgba"] = rgba
            OBS_QUEUE.append(obs)

    exit_event.set()
    llm_interface.close()


if __name__ == "__main__":
    main()
    pr2.app.close()
