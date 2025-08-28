from queue import Queue

import numpy as np
import pygame

import pr2
from pr2.llm_client import LLM
from pr2.models import JsonFieldDef, LLMInterface
from pr2.pathcfg import DataPath, load_config
from tutorials.model.llm.appendix_utils import setup_exmaple_env

"""
This tutorial demonstrates how to integrate Visual Question Answering (VQA)
tasks with Aelos using a wrapped Language Learning Model (LLM).
It highlights how an LLM can process and respond to questions based on visual
input, such as images captured by the robot, in real-time.

This tutorial introduces five methods from the LLMInterface module,
each designed to handle different types of Visual Question Answering (VQA) tasks:
- text-based
- multiple-choice
- boolean
- multiple-answer
- structured output

Students are encouraged to learn how to formulate queries
based on visual observations and text.
"""

input_queue = Queue()


def test_text_response(encoded_obs, interface: LLMInterface):
    resp = interface.respond_via_text("请描述你看到的场景.", encoded_image=encoded_obs)
    interface.print_to_console(resp)


def test_multiple_choice_question(encoded_obs, interface: LLMInterface):
    data = {
        "question": "你看到的这是什么房间?",
        "options": ["厨房", "卧室", "客厅", "浴室"],
        "answer": "厨房",
    }

    answer = interface.respond_multiple_choice_question(
        question=data["question"], options=data["options"], encoded_image=encoded_obs
    )
    answer = data["options"][answer]

    print("Test multiple choice question")
    print(f"问题: {data['question']}")
    print(f"选项: {data['options']}")
    print(f"正确答案: {data['answer']}")
    print(f"LLM's 回复: {answer}")
    print("是否回答正确:", data["answer"] == answer)


def test_boolean_question(encoded_obs, interface: LLMInterface):
    data = {
        "question": "你看到的是卧室吗?",
        "answer": False,
    }

    answer = interface.respond_boolean_question(
        question=data["question"], encoded_image=encoded_obs
    )

    print("Test boolean question")
    print(f"问题: {data['question']}")
    print(f"正确答案: {data['answer']}")
    print(f"LLM's 回复: {answer}")
    print("是否回答正确:", data["answer"] == answer)


def test_multiple_answer(encoded_obs, interface: LLMInterface):
    data = {
        "question": "请从下面选项中选出你看到的物品.",
        "options": {"苹果", "红酒", "足球"},
        "answer": {"苹果", "红酒"},
    }

    answer = interface.respond_from_candidates(
        question=data["question"], candidates=data["options"]
    )

    common = answer.intersection(data["answer"])

    print("Test multiple answer")
    print(f"问题: {data['question']}")
    print(f"选项: {data['options']}")
    print(f"正确答案: {data['answer']}")
    print(f"LLM's 回复: {answer}")
    print("是否回答正确:", len(common) == len(data["answer"]))
    print(f"回答正确比例: {len(common)} / {len(answer)}")


def test_customized_json_format(encoded_obs, interface: LLMInterface):
    data = {
        "question": "红酒在哪?",
        "options": [
            "A. 在椭圆形的餐桌上.",
            "B. 这里没有苹果.",
            "C. 在方型桌的石制台面上.",
            "D. 在微波炉上.",
        ],
        "answer": "C",
    }

    # Build input message by formatting the template
    question = data["question"]
    options = data["options"]
    option_str = "\n\t".join(options)
    input_query = f"选出正确答案,回答其编号.\n问题: {question}\n\t{option_str}"

    # Define expected JSON output format
    format_desp = [
        JsonFieldDef("observation", "str", "完整描述看到的情况,列出看到的所有的物体;"),
        JsonFieldDef(
            "summary",
            "str",
            "挑出和问题有关的所有物体,描述每一个物体的具体情况和位置;",
        ),
        JsonFieldDef("thought", "str", "基于描述分析问题逐步完成推理,说明推理结论."),
        JsonFieldDef("answer", "str", "根据结论,输出正确选项的序号(单个大写字母)"),
    ]

    # Get LLM answer with the custom JSON format
    result = interface.respond_via_json(
        query=input_query, output_description=format_desp, encoded_image=encoded_obs
    )
    answer = result.pop("answer")

    print("Test customized json format query - 1")
    print(f"问题: {data['question']}")
    print(f"选项: {data['options']}")
    print(f"正确答案: {data['answer']}")
    print(f"LLM's 回复: {answer}")
    print("是否回答正确:", data["answer"] == answer)

    # Test a simpler format
    result = interface.respond_via_json(
        query=input_query,
        output_description=format_desp[-1:],
        encoded_image=encoded_obs,
    )
    answer = result.pop("answer")

    print("Test customized json format query - 2")
    print(f"问题: {data['question']}")
    print(f"选项: {data['options']}")
    print(f"正确答案: {data['answer']}")
    print(f"LLM's 回复: {answer}")
    print("是否回答正确:", data["answer"] == answer)


def main():
    # 1. Set the environment
    env = setup_exmaple_env()

    # 2. Set up the LLM client
    model = LLM.from_config(load_config(f"{DataPath.llm}/default_model_cfg.yaml"))
    # Enable verbose mode to see the underlying prompt and response
    # Enable auto-cot will auto-add a "thought" field for structured query such as candidate filtering
    interface = LLMInterface(model, auto_cot=True, verbose=False)

    # 3. Get robot observation, provide the encoded image to llm
    obs = env.get_robot().get_obs("rgb")

    # 4. Display robot observation in pygame window
    pygame.init()
    window_size = (640, 640)
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption("Robot Camera Views")

    obs_surface = pygame.surfarray.make_surface(np.transpose(obs, (1, 0, 2)))
    obs_surface = pygame.transform.scale(obs_surface, window_size)
    screen.blit(obs_surface, (0, 0))
    pygame.display.update()

    _, encoded_obs = LLM.process_image(obs, with_base64_png=True)

    # 5. Run QA tasks
    test_text_response(encoded_obs, interface)
    print("=" * 80)
    test_boolean_question(encoded_obs, interface)
    print("=" * 80)
    test_multiple_answer(encoded_obs, interface)
    print("=" * 80)
    test_multiple_choice_question(encoded_obs, interface)
    print("=" * 80)
    test_customized_json_format(encoded_obs, interface)

    interface.close()


if __name__ == "__main__":
    main()
    pr2.app.close()
