import pr2
import numpy as np
import torch
from pr2.pathcfg import DataPath, load_config
from pr2.envs import Env
from pr2.object import UsdObjectConfig, CubeConfig
from pr2.motion_generator.action import ActionName
from pr2.motion_generator import action_register
from tutorials.motion.appendix_class import MotionGenerator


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
    brown_cube = CubeConfig(
        object_id="brown_cube",
        semantic_label="brown_cube",
        position=(-0.68577, 0.8276, 0),
        scale=(0.08, 1, 0.01),
        color=torch.tensor([0.8, 0.5, 0.257]),
    )    
    objects = [apple, plate, table, bed]
    for item in objects:
        env.add_obj_from_usd(item)
    env.add_cube(brown_cube)

def create_walking_motion():
    """创建行走动作序列，执行2步 - 大步伐、高抬腿、身体平衡"""
    # 初始位置
    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    
    # 修改后的动作序列 - 增加步幅和抬腿高度，添加身体平衡
    # 关节顺序通常是：腰部、髋部、膝部、踝部等，需要根据实际机器人调整
    
    # 阶段1：准备迈右腿，身体向左偏移
    phase1 = [0, -8, -25, 0, -15, -65, -2, 65, 0, -20, -7, 20, 3, 10, 0, -12, -11]
    
    # 阶段2：右腿高抬，身体向左偏移保持平衡，增加步幅
    phase2 = [0, -15, -35, -20, -15, -65, 50, 65, 0, -20, 60, 20, 3, -25, 0, -10, -13]
    
    # 阶段3：右腿向前伸展，准备着地，步幅增大
    phase3 = [0, -15, -35, -20, -15, -65, 35, 65, 0, -20, -35, 20, 3, 50, 3, -12, -11]
    
    # 阶段4：右腿着地，身体重心转移，准备迈左腿
    phase4 = [0, -15, 15, -20, 25, -65, 15, 65, 35, -20, 3, 20, 15, 0, 25, 11, 10]
    
    # 阶段5：迈左腿，身体向右偏移，左腿高抬
    phase5 = [0, 15, 15, 20, 30, -65, 5, 65, -50, -20, -3, 20, -60, -3, 25, 13, 10]
    
    # 阶段6：左腿向前伸展，身体向右偏移保持平衡
    phase6 = [0, 15, 15, 20, 30, -65, 0, 65, -35, -20, -3, 20, 35, -3, -50, 11, 12]
    
    # 阶段7：左腿着地，身体重心转移回中心
    phase7 = [0, 15, -25, 20, -15, -65, -35, 65, -15, -20, -15, 20, -3, -25, 0, -10, -11]
    
    # 阶段8：继续右腿迈步，身体向左偏移
    phase8 = [0, -15, -35, -20, -15, -65, 30, 65, 0, -20, 60, 20, 3, -35, 3, -10, -11]
    
    # 阶段9：回到准备位置
    phase9 = [0, 0, -25, 0, -15, -65, -2, 65, 0, -20, -7, 20, 3, 10, 0, -12, -11]
    
    # 阶段10：回到初始位置
    phase10 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    
    # 调整时间间隔以适应更大的动作
    motion_sequence = [
        (phase1, 40),    # 准备时间稍长
        (phase2, 25),    # 高抬腿需要更多时间
        (phase3, 25),    # 伸展需要时间
        (phase4, 30),    # 着地和重心转移
        (phase5, 25),    # 左腿高抬
        (phase6, 25),    # 左腿伸展
        (phase7, 30),    # 着地
        (phase8, 25),    # 继续右腿
        (phase9, 30),    # 回到准备
        (phase10, 40),   # 回到初始
    ]
    
    walking_motion = MotionGenerator(initial_positions, motion_sequence)
    walking_motion.update_trajectory()
    return walking_motion.get_full_trajectory()


def main():
    # Load the default environment configuration from the YAML file
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")

    # Set up the environment to use the "kitchen" scene
    default_env_cfg["scene"]["folder_name"] = "challenge"
    default_env_cfg["scene"]["file_name"] = "challenge_scene.usd"

    env = Env(default_env_cfg)
    add_objects_to_env(env)

    # Note: Always call `env.reset()` after initializing the environment
    # and loading the robot or scene.
    env.load_robot()
    env.reset()

    # 创建行走动作序列
    walking_actions = create_walking_motion()
    
    # 添加前进2步动作
    forward_actions = action_register.action_database[ActionName.FORWARD_1_STEP].motion_sequence * 2
    
    print("开始大步伐行走2步，高抬腿并保持平衡...")
    action = None
    
    while pr2.app.is_running:
        # If simulation is stopped, then exit.
        # Important: Please do not remove this line.
        if env.is_stopped:
            break
        
        # 自动执行行走动作
        if walking_actions:
            action = walking_actions.pop(0)
        elif forward_actions:  # 行走完成后执行前进2步
            action = forward_actions.pop(0)
        
        env.step(action)

    # scene = env.get_scene()
    # Save the your custom scene to data/scene/my_challenge/my_challenge.usd
    # scene.save(folder_name="my_challenge", file_name="my_challenge.usd")


if __name__ == "__main__":
    main()
    pr2.app.close()
