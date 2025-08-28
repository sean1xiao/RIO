import pr2
import numpy as np
from pr2.pathcfg import DataPath, load_config
from pr2.envs import Env
from pr2.object import UsdObjectConfig
from pr2.motion_generator.keyboardinput import KeyboardCmd
from pr2.action_register import ActionRegister
from collections import deque


def add_objects_to_env(env):
    apple = UsdObjectConfig(
        object_id="apple_01",
        file_path="fruit/apple.usd",
        semantic_label="apple",
        position=(0.34, 0.56, 0.22),
        orient=(0.70241, 0.71177, 0, 0),
        mass=0.01,
    )

    plate = UsdObjectConfig(
        object_id="plate_01",
        file_path="dinner_ware/plate.usd",
        semantic_label="plate",
        position=(0.34, 0.55, 0.2),
        mass=0.01,
    )
    
    table = UsdObjectConfig(
        object_id="dining_table_01",
        file_path="dining_table/dining_table.usd",
        semantic_label="table",
        position=(0.34, 0.6, 0),
        mass=0.01,
    )
    bed = UsdObjectConfig(
        object_id="bed_01",
        file_path="bed/bed.usd",
        semantic_label="bed",
        position=(0.62, -1, 0),
        orient=(1, 0, 0, 50),
        mass=0.01,
    )
    objects = [apple, plate, table, bed]
    for item in objects:
        env.add_obj_from_usd(item)


def register_actions(action_register):
    """注册机器人动作"""
    # 根据图片中的动作注册
    action_register.register_action("BoxBack2", "BoxBack2.json", "")
    action_register.register_action("BoxForward2", "BoxForward2.json", "")
    action_register.register_action("BoxLeftTurn2", "BoxLeftTurn2.json", "")
    action_register.register_action("BoxRightTurn2", "BoxRightTurn2.json", "")
    
    # 可以根据需要添加更多动作
    # action_register.register_action("其他动作名", "动作文件.json", "描述")


def execute_action_sequence(env, action_register, action_list):
    """执行动作序列"""
    action = np.zeros((env.num_robots, env.num_actions))
    
    for action_name in action_list:
        print(f"执行动作: {action_name}")
        
        # 从动作注册器获取动作序列
        action_cmd = action_register.action_database[action_name]
        motion_sequence = action_cmd.motion_sequence
        
        # 执行动作序列中的每个动作
        while motion_sequence:
            action[0, :] = motion_sequence.popleft()  # 假设机器人ID为0
            env.step(action)
        
        # 在动作之间添加小延迟
        for _ in range(10):
            env.step()


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "challenge" scene
    default_env_cfg["scene"]["folder_name"] = "challenge"
    default_env_cfg["scene"]["file_name"] = "challenge_scene.usd"

    env = Env(default_env_cfg)
    add_objects_to_env(env)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or scene.
    env.load_robot()
    env.reset()

    # 创建动作注册器
    action_register = ActionRegister()
    
    # 注册动作
    register_actions(action_register)

    # initialize the keyboard input
    kb_input = KeyboardCmd(env, (0, 0, 0), (1, 0, 0, 0))
    kb_input.initialize()
    action = np.zeros((env.num_robots, env.num_actions))

    # 定义要执行的动作序列（根据图片中的内容）
    action_list = deque(["BoxBack2", "BoxForward2", "BoxLeftTurn2", "BoxRightTurn2"])
    
    # 执行动作序列
    print("开始执行动作序列...")
    execute_action_sequence(env, action_register, action_list)
    print("动作序列执行完成")

    # 继续运行仿真，允许键盘控制
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break

        # press up/down/left/right to control the robot
        # press 'r' to reset the robot to the initial position
        kb_input.get_keyboard_cmd()
        action_cmd = kb_input.action_cmd
        action_name, robot_id, motion_sequence = (
            action_cmd[0],
            action_cmd[1],
            action_cmd[2],
        )
        
        # 如果有键盘输入的动作序列，则执行
        while motion_sequence:
            action[robot_id, :] = motion_sequence.popleft()
            env.step(action)
        env.step()

    # scene = env.get_scene()
    # Save the your custom scene to data/scene/my_challenge/my_challenge.usd
    # scene.save(folder_name="my_challenge", file_name="my_challenge.usd")


if __name__ == "__main__":
    main()
    pr2.app.close()