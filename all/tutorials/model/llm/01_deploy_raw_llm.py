import sys
import threading
import traceback
from queue import Queue

from pr2.llm_client import LLM, colored_print
from pr2.pathcfg import DataPath, load_config

input_queue = Queue()

"""
This tutorials demonstrates how to use our APIs to interact with an OpenAI-compatible LLM.

By default, the model used in our tutorials is `minicpm-v:latest`.
For more details, please refer to the official repository: MiniCPM-V GitHub.

Instructions:
1. Once the script starts, you will see
"你好!我是Aelos,一个设计用于在各种环境中与人类互动的智能具身机器人。我被编程为执行任务、回答问题和提供帮助"
in the console.
2. Type anything to interact with the model in real-time.
3. To exit the session, simply type /exit in the command line.

Note: Ensure that the model server is running before using this tutorial.

- To run in simulator (default mode):
    python tutorials/model/llm/01_deploy_raw_llm.py
- To run without the simulator:
    python tutorials/model/llm/01_deploy_raw_llm.py --no-sim
"""


def read_input(exit_event):
    """
    Read user input from the command line and put it into the input queue.

    Args:
        exit_event: threading.Event that signals the end of the program.

    This function needs to run in a separate thread and is responsible for reading user
    input from the command line. If the user types "exit", the exit event is set
    and the program exits. Otherwise, the input is put into the input queue.
    """
    while not exit_event.is_set():
        try:
            buffer = sys.stdin.readline().strip()
            if buffer == "/exit":
                exit_event.set()
            elif len(buffer) > 0:
                input_queue.put(buffer)  # 将输入放入队列
        except KeyboardInterrupt:
            traceback.print_exc()
            exit_event.set()


def main():
    # 1. Create a thread to read user input from the command line
    exit_event = threading.Event()
    input_thread = threading.Thread(target=read_input, args=(exit_event,))
    input_thread.daemon = True
    input_thread.start()

    # 2. Set up the LLM client
    llm = LLM.from_config(load_config(f"{DataPath.llm}/default_model_cfg.yaml"))

    # 3. Set up the system prompt
    system_prompt = llm.create_prompt(
        content="你是一个房屋环境中的智能具身机器人,你的名字是Aelos.",
        role="system",
    )
    # Maintain history
    history_prompts = [system_prompt]
    # 4. Interact with the LLM
    input_queue.put("介绍你自己,告知用户可以在命令行中输入信息了.")
    while not exit_event.is_set():
        try:
            # 4.1. Get user input
            if input_queue.empty():
                continue
            # 4.2. Make user input into a prompt and add it to the history
            prompt = llm.create_prompt(
                content=input_queue.get(),
                role="user",
            )
            history_prompts.append(prompt)
            # 4.3. Get a response from the LLM with history prompts
            message, resp = llm.chat(history_prompts, json_format=False)
            colored_print(resp, "blue")
            # 4.4. Add the response to the history
            history_prompts.append(message)

        except KeyboardInterrupt:
            # 5. Exit the program if the user presses Ctrl+C
            exit_event.set()


if __name__ == "__main__":
    main()
