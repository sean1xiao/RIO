import numpy as np

from pr2.motion_generator import ActionName, action_register

"""
This is a simple strategy that processes user input and determines
whether to execute an action or generate a textual response.

- If no action is needed:
  The LLM will generate a textual response to the user input.

- If an action is needed:
  The LLM selects an appropriate action from the provided action list and
  generates a response referencing the chosen action's description.

The result of this strategy will be added to the robot's action sequence.
Use `llm_interface.print_to_console` to send responses to the user via text.
"""


ACTION_DATABASE = action_register.action_database
# Action list that this strategy allows the robot to execute
ACTIONS = [
    ACTION_DATABASE[ActionName.FORWARD_1_STEP],
    ACTION_DATABASE[ActionName.BACK_2_STEP],
    ACTION_DATABASE[ActionName.LEFT_TURN_1S],
    ACTION_DATABASE[ActionName.RIGHT_TURN_1S],
    ACTION_DATABASE[ActionName.WAVE_HANDS],
]


def action_or_text_strategy(llm_interface, user_input: str, observation: np.ndarray):
    """
    Args:
        llm_interface (LLMInterface): Interface for interacting with the LLM.
        user_input (str): The input provided by the user.
        observation (dict): Current rgba observations relevant to decision-making.

    Returns:
        Action or None: The selected action to be executed by the robot
    """
    # If no user input is provided, do nothing
    if user_input is None:
        return None

    llm_interface.print_to_console(user_input, role="user")

    action_desp = llm_interface.get_description_of_actions(ACTIONS)

    # Formulate a question for the LLM to determine if an action is required
    question = f"""用户输入: {user_input}
        分析用户输入, 在当前情景下是否可以做个动作?
        可用动作如下:
        {action_desp}"""

    could_act = llm_interface.respond_boolean_question(question, observation)

    if not could_act:
        # If no selected action, generate a textual response and
        # log it as the robot's reply
        response = llm_interface.respond_via_text(user_input, observation)
        llm_interface.print_to_console(response)
        return None

    # Generate a response referencing the chosen action
    action = llm_interface.respond_from_actions(user_input, ACTIONS, observation)
    if action is None:
        llm_interface.print_to_console("对不起, 我不理解这个指令, 暂时还找不到相应的动作, 请您换个指令或问法")
        return None
    query = f"""针对用户的输入信息,你接下来将会{action.description}
    用户输入: {user_input}
    参考以上信息回复用户"""
    response = llm_interface.respond_via_text(query)
    llm_interface.print_to_console(response)

    # Return the selected action to be executed by the robot
    return action
