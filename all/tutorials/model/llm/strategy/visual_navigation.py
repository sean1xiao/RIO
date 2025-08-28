from pr2.llm_client import LLM
from pr2.motion_generator import ActionName, action_register

"""
This strategy enables a robot to process visual observations and determine
the next action to take, such as moving forward, turning left, or turning right,
based on the presence and location of a target object.
"""


ACTION_DATABASE = action_register.action_database
# Action list that this strategy allows the robot to execute
ACTIONS = [
    ACTION_DATABASE[ActionName.FORWARD_1_STEP],
    ACTION_DATABASE[ActionName.LEFT_TURN_1S],
    ACTION_DATABASE[ActionName.RIGHT_TURN_1S],
    ACTION_DATABASE[ActionName.PICK],
]


def navigation_strategy(llm_interface, user_input: str, obs):
    target_object = user_input.split(" ")[-1]

    _, encoded_obs = LLM.process_image(obs, with_base64_png=True)

    question = f"你能看到{target_object}吗?"
    can_see = llm_interface.respond_boolean_question(
        question, encoded_image=encoded_obs
    )
    if not can_see:
        return ACTIONS[3], True

    question = f"你能看到和{target_object}接触的地面吗?"
    can_see = llm_interface.respond_boolean_question(
        question, encoded_image=encoded_obs
    )
    if not can_see:
        return ACTIONS[3], True

    width = obs.shape[1]
    middle_obs = obs[:, width // 3 : 2 * width // 3]
    _, middle_obs = LLM.process_image(middle_obs, with_base64_png=True)
    question = f"你能看到{target_object}吗?"
    front = llm_interface.respond_boolean_question(question, encoded_image=middle_obs)
    if front:
        llm_interface.print_to_console(f"我看到{target_object}在我的正前方,我即将向前一步")
        action = ACTIONS[0]
    else:
        _, left_obs = LLM.process_image(obs[:, 0 : width // 3], with_base64_png=True)
        question = f"你能看到{target_object}吗?"
        left = llm_interface.respond_boolean_question(question, encoded_image=left_obs)
        if left:
            llm_interface.print_to_console(f"我看到{target_object}在我的左方,我即将向左一步")
            action = ACTIONS[1]
        else:
            llm_interface.print_to_console(f"我看到{target_object}在我的右方,我即将向右一步")
            action = ACTIONS[2]

    return action, False
