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
from tutorials.model.llm.strategy import action_or_text_strategy

"""
This tutorial demonstrates how to interact with Aleos using natural language.

In this tutorial, we provide the following components:

1. **`handle_obs_and_input` function**: This function processes observations
    from the PR2 environment and user input, passing it into the LLM for further handling.

2. **`action_or_text_strategy` strategy**: This strategy decides whether to
    execute a predefined action or generate a textual response based
    on user input and observations.

Students are encouraged to customize their own strategies to learn how to:
- Utilize an LLM to handle terminal-based user input.
- Generate appropriate responses to the user.
- Execute actions based on the interaction.

The tutorial also introduces queues to manage interaction data, including:
- **User input queue**: To collect and process inputs from the user.
- **Observation queue**: To store robot/environment observations.
- **Action queue**: To manage and sequence actions to be executed by the robot.
"""

ACTION_QUEUE = deque(maxlen=1)
# Example input
USER_INPUT_QUEUE = deque([])
USER_INPUT_QUEUE.append("你好")
USER_INPUT_QUEUE.append("走近一点")
USER_INPUT_QUEUE.append("挥挥手")
USER_INPUT_QUEUE.append("再见")

OBS_QUEUE = deque(maxlen=1)


def handle_obs_and_input(exit_event: threading.Event, llm_interface: LLMInterface):
    """
    Handles user input and processes environment observations in real-time.

    This function:
    - Reads user input from the command line and appends it to the `USER_INPUT_QUEUE`.
    - Combines user input with the latest observation (if available) and passes them to a strategy.
    - Queues any action returned by the strategy for execution.

    Args:
        llm_interface (LLMInterface): The interface for interacting with the LLM.
    """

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
                break

        # Process only if observations is are available
        # Need to process if (1.there's no action) or (2. there are user inputs)
        user_input = None
        if OBS_QUEUE and ((not ACTION_QUEUE or USER_INPUT_QUEUE)):
            # Get the latest user input
            if USER_INPUT_QUEUE:
                user_input = USER_INPUT_QUEUE.popleft()
                if user_input == "/exit":
                    sys.exit(0)

            # Get the latest observation and encode it as needed
            obs = OBS_QUEUE.popleft()["rgba"]
            _, encoded_obs = LLM.process_image(obs, with_base64_png=True)

            # Use the strategy to decide the response or action
            action = action_or_text_strategy(llm_interface, user_input, encoded_obs)
            if action is not None:
                ACTION_QUEUE.append(action)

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
        args=(
            exit_event,
            llm_interface,
        ),
    )
    handle_llm.start()
    action = np.zeros((env.num_robots, env.num_actions))
    robot = env.get_robot()
    while pr2.app.is_running() and not exit_event.is_set():
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        # Execute actions from the action queue
        if ACTION_QUEUE:
            actions = ACTION_QUEUE.popleft()
            motion_sequence = actions.motion_sequence
            while motion_sequence:
                action = motion_sequence.popleft()
                env.step(action)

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
