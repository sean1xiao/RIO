import pr2
import numpy as np
import torch
import re
from pr2.pathcfg import DataPath, load_config
from pr2.envs import Env
from pr2.object import UsdObjectConfig, CubeConfig
from tutorials.motion.appendix_class import MotionGenerator
import time

motor_offset = np.array(
    [100, 100, 100, 100, 100, 100, 93, 100, 107, 100, 55, 100, 145, 124, 76, 100, 100]
)

def load_motion_from_file(filename):
    """
    Load a motion sequence from a file
    """
    with open(filename, "r", encoding="utf-8") as file:
        content = file.read()

    motion_sequence = []
    initial_positions = []
    pattern = r"SPEED (\d+)((?:\nMOTOR[A-E],[^\n]+)+)"

    conversion_ids = [4, 2, 1, 15, 14, 13, 8, 5]
    joint_reorder_idx = [16, 10, 4, 13, 9, 11, 3, 14, 8, 12, 2, 15, 7, 1, 6, 0, 5]

    matches = re.findall(pattern, content)

    for i, match in enumerate(matches):
        speed = int(match[0])
        motor_block = match[1]

        motors = re.findall(r"MOTOR[A-E],([\d,]+)", motor_block)
        motor_values = np.array(
            [int(value) for motor in motors for value in motor.split(",")]
        )

        motor_values[conversion_ids] = 200 - motor_values[conversion_ids]
        joint_values = motor_values[joint_reorder_idx] - motor_offset

        if i == 0:
            initial_positions = joint_values.tolist()
        else:
            num_pts = int(400 / speed) + 1
            motion_sequence.append((joint_values.tolist(), num_pts))

    print(f"Motion sequence loaded from '{filename}'")
    return initial_positions, motion_sequence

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
    # 添加蓝色立方体（作为目标区域）
    blue_cube = CubeConfig(
        object_id="blue_target_cube",
        semantic_label="blue_section",
        position=(-0.4, -0.5, 0),
        scale=(0.15, 0.15, 0.05),
        color=torch.tensor(np.array([0, 0, 1])),
    )
    
    objects = [apple, plate, table, bed]
    for item in objects:
        env.add_obj_from_usd(item)
        
    env.add_cube(blue_cube)

def main():
    # 加载环境配置
    default_env_cfg = load_config(f"{DataPath.cfg}/default_env_cfg.yaml")
    default_env_cfg["scene"]["folder_name"] = "challenge"
    default_env_cfg["scene"]["file_name"] = "challenge_scene.usd"

    env = Env(default_env_cfg)
    add_objects_to_env(env)
    env.load_robot()
    env.reset()

    action = np.zeros((env.num_robots, env.num_actions))
    
    # 初始站立姿势
    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    standing_action = np.array(initial_positions) * np.pi / 180
    
    # 站立阶段计时
    stand_start_time = time.time()
    stand_duration = 2.0  # 站立2秒
    
    # 增强版行走动作序列 - 更高抬腿、更大步幅
    # 关节顺序说明：[腰部旋转, 髋关节左右, 髋关节前后, 膝关节, 踝关节]
    # 左腿索引：5,7,9,11 / 右腿索引：6,8,10,12
    
    # 高抬腿大步走动作序列 (角度制)
    phase1 = [0, 0, -15, 0, -10, -75, -5, 75, 0, -30, -15, 30, 5, 10, 0, -15, -15]  # 准备抬腿
    phase2 = [0, -15, -20, -15, -10, -80, 65, 80, -12, -40, 60, 40, 5, -20, 0, -15, -18]  # 右腿高抬
    phase3 = [0, -15, -20, -15, -10, -80, 30, 80, 0, -40, -25, 40, 5, 45, 5, -18, -20]  # 右腿前伸
    phase4 = [0, -15, 10, -15, 15, -80, 10, 80, 30, -40, 5, 40, 15, 0, 25, 15, 15]  # 右腿落地
    phase5 = [0, 15, 8, 15, 20, -80, 5, 80, -45, -40, -5, 40, -50, -5, 20, 20, 15]  # 左腿高抬
    phase6 = [0, 15, 8, 15, 20, -80, 0, 80, -30, -40, -5, 40, -25, -5, -45, 15, 18]  # 左腿前伸
    phase7 = [0, 15, -18, 15, -12, -80, -30, 80, -10, -40, -15, 40, -5, -25, 0, -15, -15]  # 左腿落地
    phase8 = [0, -15, -20, -15, -10, -80, 25, 80, 0, -40, 50, 40, 5, -30, 5, -15, -15]  # 回到中间
    phase9 = [0, 0, -15, 0, -10, -75, -5, 75, 0, -30, -15, 30, 5, 10, 0, -15, -15]  # 准备姿势
    phase10 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]  # 站立姿势
    
    # 完整行走序列(2步)
    motion_sequence = [
        (phase1, 25), (phase2, 20), (phase3, 20), (phase4, 25),  # 第一步
        (phase5, 20), (phase6, 20), (phase7, 25),                # 第二步
        (phase8, 20), (phase9, 25), (phase10, 30)                # 回到站立
    ]
    
    walking_motion = MotionGenerator(initial_positions, motion_sequence)
    walking_motion.update_trajectory()
    action_lst = walking_motion.get_full_trajectory()
    
    walking = False  # 是否开始行走的标志

    while pr2.app.is_running:
        if env.is_stopped:
            break
        
        # 站立阶段
        if not walking and (time.time() - stand_start_time) < stand_duration:
            action[0, :] = standing_action
            env.step(action)
            continue
        
        # 开始行走
        if not walking:
            walking = True
            print("开始高抬腿大步行走...")
        
        # 行走阶段
        if action_lst:
            action[0, :] = action_lst.pop(0)
            env.step(action)
        else:
            # 行走完成后加载并执行新动作
            if not hasattr(env, 'additional_motion_loaded'):
                initial_positions, motion_sequence = load_motion_from_file(
                    "tutorials/motion/appendix_walking_motion.src"
                )
                additional_motion = MotionGenerator(initial_positions, motion_sequence)
                additional_motion.update_trajectory()
                additional_action_lst = additional_motion.get_full_trajectory()
                env.additional_motion_loaded = True
                
            if additional_action_lst:
                action[0, :] = additional_action_lst.pop(0)
                env.step(action)
            else:
                # 所有动作完成后保持站立
                action[0, :] = standing_action
                env.step(action)

if __name__ == "__main__":
    main()
    pr2.app.close()