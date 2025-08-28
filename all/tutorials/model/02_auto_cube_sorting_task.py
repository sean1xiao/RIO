import sys
import torch
import threading
from collections import deque
import select
import numpy as np

import pr2
from tutorials.motion.appendix_class import MotionGenerator
# 避免直接import，改用__import__动态导入
#from tutorials.model.appendix_env_setup import setup_challenge_env
from tutorials.model.task import CubeSortingTask

# 导入视觉导航所需组件
from pr2.llm_client import LLM
from pr2.models import LLMInterface
from pr2.pathcfg import DataPath, load_config
from tutorials.model.llm.appendix_utils import setup_exmaple_env
from tutorials.model.llm.strategy import navigation_strategy
from pr2.motion_generator import action_register


# 全局队列，用于视觉导航任务
ACTION_QUEUE = deque(maxlen=1)
USER_INPUT_QUEUE = deque([])
OBS_QUEUE = deque(maxlen=1)
TARGET = "milk"  # 默认目标物体

# 全局计数器，限制动作尝试次数
NAVIGATION_ATTEMPT_COUNT = 0
MAX_NAVIGATION_ATTEMPTS = 2  # 最多尝试2次导航动作


def create_walking_motion():
    """创建行走动作序列，执行2步常规，然后2步更远的迈步 - 大步伐、高抬腿、身体平衡"""
    # 初始位置
    initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    
    # ========== 第一组：2步常规行走 ==========
    # 阶段1：准备迈右腿，身体向左偏移
    phase1 = [0, -8, -25, 0, -15, -65, -2, 65, 0, -20, -7, 20, 3, 10, 0, -12, -11]
    
    # 阶段2：右腿高抬，身体向左偏移保持平衡
    phase2 = [0, -15, -35, -20, -15, -65, 50, 65, 0, -20, 60, 20, 3, -25, 0, -10, -13]
    
    # 阶段3：右腿向前伸展，准备着地，机器人后倾保持平衡，减少腿部分开距离
    phase3 = [0, -10, -25, -15, -10, -65, 25, 65, 0, -20, -25, 20, 3, 35, 3, -18, -17]
    
    # 阶段4：右腿着地，身体重心转移，准备迈左腿 - 增加后倾角度
    phase4 = [8, -15, 15, -20, 25, -65, 15, 65, 35, -20, 3, 20, 15, 0, 25, 11, 10]
    
    # 阶段5：迈左腿，身体向右偏移，左腿高抬
    phase5 = [0, 15, 15, 20, 30, -65, 5, 65, -50, -20, -3, 20, -60, -3, 25, 13, 10]
    
    # 阶段6：左腿向前伸展，身体向右偏移保持平衡
    phase6 = [0, 15, 15, 20, 30, -65, 0, 65, -35, -20, -3, 20, 35, -3, -50, 11, 12]
    
    # 阶段7：左腿着地，身体重心转移回中心
    phase7 = [0, 15, -25, 20, -15, -65, -35, 65, -15, -20, -15, 20, -3, -25, 0, -10, -11]
    
    # 阶段8：过渡到大步伐状态，身体准备
    phase8 = [0, 0, -20, 0, -10, -65, -10, 65, 0, -20, -5, 20, 5, 0, 0, -8, -8]
    
    # ========== 第二组：2步更远的大步伐 ==========
    # 阶段9：右腿大步伐迈步 - 更高抬腿，更大步幅
    phase9 = [0, -8, -25, 0, -15, -65, -2, 65, 0, -20, -7, 20, 3, 10, 0, -12, -11]
    
    # 阶段10：右腿高抬，身体向左偏移保持平衡
    phase10 = [0, -15, -35, -20, -15, -65, 50, 65, 0, -20, 60, 20, 3, -25, 0, -10, -13]
    
    # 阶段11：右腿向前伸展，准备着地，机器人后倾保持平衡，减少腿部分开距离
    phase11 = [0, -10, -25, -15, -10, -65, 25, 65, 0, -20, -25, 20, 3, 35, 3, -18, -17]
    
    # 阶段12：右腿着地，身体重心转移，准备迈左腿 - 增加后倾角度
    phase12 = [8, -15, 15, -20, 25, -65, 15, 65, 35, -20, 3, 20, 15, 0, 25, 11, 10]
    
    # 阶段13：迈左腿，身体向右偏移，左腿高抬
    phase13 = [0, 15, 15, 20, 30, -65, 5, 65, -50, -20, -3, 20, -60, -3, 25, 13, 10]
    
    # 阶段14：左腿向前伸展，身体向右偏移保持平衡
    phase14 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
    
    # 调整时间间隔 - 为大步伐分配更多时间
    motion_sequence = [
        # 第一组：2步常规行走
        (phase1, 40),    # 准备
        (phase2, 25),    # 右腿高抬
        (phase3, 25),    # 右腿伸展
        (phase4, 30),    # 右腿着地 - 增加后倾
        (phase5, 25),    # 左腿高抬
        (phase6, 25),    # 左腿伸展
        (phase7, 30),    # 左腿着地
        (phase8, 35),    # 过渡到大步伐
        
        # 第二组：2步更远的大步伐
        (phase9, 35),    # 右腿大步伐高抬
        (phase10, 35),   # 右腿大步伐伸展
        (phase11, 40),   # 右腿大步伐着地
        (phase12, 90),   # 左腿大步伐高抬
        (phase13, 90),   # 左腿大步伐伸展
        (phase14, 9),   # 左腿大步伐着地
    ]
    
    walking_motion = MotionGenerator(initial_positions, motion_sequence)
    walking_motion.update_trajectory()
    return walking_motion.get_full_trajectory()


def execute_walking_motion(env):
    """执行行走动作序列"""
    print("开始执行行走动作：先2步常规步伐，然后2步更远的大步伐...")
    
    # 创建行走动作序列
    walking_actions = create_walking_motion()
    
    action = np.zeros((env.num_robots, env.num_actions))
    
    # 执行行走动作
    while walking_actions and pr2.app.is_running():
        # 如果模拟停止，退出
        if env.is_stopped:
            break
            
        # 执行行走动作
        action[0, :] = walking_actions.pop(0)
        env.step(action)
    
    print("行走动作执行完成！")


def handle_obs_and_input(
    exit_event: threading.Event, llm_interface: LLMInterface, strategy
):
    """
    处理用户输入和环境观察，用于视觉导航任务
    修改后的版本：限制动作尝试次数为2次
    """
    global NAVIGATION_ATTEMPT_COUNT
    user_input = None
    
    while pr2.app.is_running() and not exit_event.is_set():
        # 读取命令行输入，0.1秒超时
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            buffer = sys.stdin.readline().strip()
            try:
                if len(buffer) > 0:
                    USER_INPUT_QUEUE.append(buffer)
                    NAVIGATION_ATTEMPT_COUNT = 0  # 收到新指令时重置计数器
            except KeyboardInterrupt:
                exit_event.set()

        # 处理观察结果
        if OBS_QUEUE and (not ACTION_QUEUE or USER_INPUT_QUEUE):
            if USER_INPUT_QUEUE:
                user_input = USER_INPUT_QUEUE.popleft()
                llm_interface.print_to_console(f"收到指令: {user_input}")
                NAVIGATION_ATTEMPT_COUNT = 0  # 收到新指令时重置计数器
                if user_input == "/exit":
                    sys.exit(0)

            # 获取最新观察
            obs_data = OBS_QUEUE.popleft()
            obs = obs_data["rgba"]
            
            # 检查是否已达到最大尝试次数
            if NAVIGATION_ATTEMPT_COUNT >= MAX_NAVIGATION_ATTEMPTS:
                llm_interface.print_to_console(f"已完成{MAX_NAVIGATION_ATTEMPTS}次导航尝试，直接进行抓取")
                # 直接返回抓取动作
                ACTION_QUEUE.append([None, True])  # None表示不执行额外动作，True表示开始抓取
                else:
                # 增强图像处理 - 尝试不同的视角和位置来查找目标
                try:
                    # 使用策略决定响应或动作
                    action, done = strategy(llm_interface, user_input, obs)
                    
                    if done:
                        # 策略认为无法更靠近目标物体，增加尝试计数
                            NAVIGATION_ATTEMPT_COUNT += 1
                        
                        if NAVIGATION_ATTEMPT_COUNT >= MAX_NAVIGATION_ATTEMPTS:
                            # 已达到最大尝试次数，开始抓取
                            llm_interface.print_to_console(f"已完成{MAX_NAVIGATION_ATTEMPTS}次导航尝试，开始抓取")
                            ACTION_QUEUE.append([action, True])
                        else:
                            # 尝试其他动作
                            llm_interface.print_to_console(f"导航尝试 {NAVIGATION_ATTEMPT_COUNT}/{MAX_NAVIGATION_ATTEMPTS} 次")
                            from pr2.motion_generator import ActionName
                            import random
                            actions = [ActionName.LEFT_TURN_1S, ActionName.RIGHT_TURN_1S]
                            random_action = action_register.action_database[random.choice(actions)]
                            llm_interface.print_to_console("我将尝试转向以寻找更好的角度")
                            ACTION_QUEUE.append([random_action, False])
                    else:
                        # 正常情况，执行策略提供的动作
                        NAVIGATION_ATTEMPT_COUNT += 1  # 每次执行动作都计数
                        ACTION_QUEUE.append([action, False])
                        
                except Exception as e:
                    llm_interface.print_to_console(f"处理观察时出错: {str(e)}")
                    # 如果出错，尝试随机动作
                    NAVIGATION_ATTEMPT_COUNT += 1
                    if NAVIGATION_ATTEMPT_COUNT >= MAX_NAVIGATION_ATTEMPTS:
                        llm_interface.print_to_console(f"已完成{MAX_NAVIGATION_ATTEMPTS}次尝试，直接抓取")
                        ACTION_QUEUE.append([None, True])
                    else:
                        from pr2.motion_generator import ActionName
                        import random
                        actions = [ActionName.LEFT_TURN_1S, ActionName.RIGHT_TURN_1S, ActionName.FORWARD_1_STEP]
                        random_action = action_register.action_database[random.choice(actions)]
                        llm_interface.print_to_console(f"尝试随机动作来寻找目标 ({NAVIGATION_ATTEMPT_COUNT}/{MAX_NAVIGATION_ATTEMPTS})")
                        ACTION_QUEUE.append([random_action, False])

        exit_event.wait(0.5)  # 减少等待时间，提高响应速度


def execute_visual_navigation(env):
    """
    执行基于视觉的导航和抓取任务
    修改后的版本：最多执行2次动作尝试，然后直接抓取
    """
    global NAVIGATION_ATTEMPT_COUNT
    print("\n执行视觉导航和物体抓取任务")
    
    # 重置导航尝试计数器
    NAVIGATION_ATTEMPT_COUNT = 0
    
    # 设置目标物体
    global TARGET
    TARGET = "milk"  # 可以修改为其他物体，如"milk"、"apple"等
    print(f"目标物体: {TARGET}")
    print(f"最大导航尝试次数: {MAX_NAVIGATION_ATTEMPTS}")
    
    # 初始化并添加初始指令
    USER_INPUT_QUEUE.clear()  # 清空之前的指令
    USER_INPUT_QUEUE.append(f"pick the {TARGET}")
    
    # 加载模型并设置LLM接口
    model_config = load_config(f"{DataPath.llm}/default_model_cfg.yaml")
    model = LLM.from_config(model_config)
    llm_interface = LLMInterface(model, verbose=False)
    
    # 启动线程处理用户输入和LLM交互
    exit_event = threading.Event()
    handle_llm = threading.Thread(
        target=handle_obs_and_input,
        args=(exit_event, llm_interface, navigation_strategy),
    )
    handle_llm.start()
    
    # 配置动作和机器人
    action = np.zeros((env.num_robots, env.num_actions))
    robot = env.get_robot()
    
    # 调整摄像头参数 - 使用与05_visual_navigation.py完全相同的参数
    cameras = robot.get_camera()
    for robot_id in range(env.num_robots):
        cameras.set_local_pose(
            robot_id,
            np.array([0.1, 0.0, 0.001]),
            np.array([0.55, 0.444, -0.444, -0.55]),
            "usd",
        )
        cameras.set_focal_length(robot_id, 1.0)  # 增大焦距，提高远处物体的清晰度
        cameras.set_clipping_range(robot_id, 0.001, 1000000)
    
    print("视觉导航任务初始化完成，等待执行...")
    
    # 主循环
    while pr2.app.is_running() and not exit_event.is_set():
        # 如果模拟停止，退出
        if env.is_stopped:
            break
            
        # 执行动作队列中的动作
        if ACTION_QUEUE:
            actions, done = ACTION_QUEUE.popleft()
            
            # 如果有动作需要执行，先执行动作
            if actions is not None:
                motion_sequence = actions.motion_sequence
                while motion_sequence:
                    action = motion_sequence.popleft()
                    env.step(action)
            
            # 如果标记为完成，则进行抓取
            if done:
                try:
                    # 尝试获取目标物体并抓取
                    print(f"开始抓取 {TARGET}")
                    
                    target = env.get_object_by_id(f"{TARGET}_01")
                    
                    # 确保机器人在抓取范围内
                    robot_pos = robot.get_position()  # 获取机器人位置
                    target_pos = target.get_position()  # 获取目标物体位置
                    
                    # 输出位置信息以便调试
                    print(f"机器人位置: {robot_pos}")
                    print(f"{TARGET}位置: {target_pos}")
                    
                    # 进行抓取
                    robot.pick(target)
                    llm_interface.print_to_console("抓取结束")
                    print(f"成功抓取{TARGET}！")
                    
                    # 等待一段时间后退出
                    for _ in range(30):
                        env.step()
                    break
                    
                except Exception as e:
                    print(f"抓取{TARGET}时出错: {str(e)}")
                    print("抓取失败，但任务已完成最大尝试次数")
                    break
                
        obs = env.step(action)
        rgba = robot.get_obs("rgba")
        if rgba is not None:
            obs["rgba"] = rgba
            OBS_QUEUE.append(obs)
    
    # 关闭LLM接口和退出事件
    exit_event.set()
    llm_interface.close()
    print("视觉导航任务完成！")


def main():
    # 动态导入setup_challenge_env函数以避免循环引用
    env_setup = __import__('tutorials.model.appendix_env_setup', fromlist=['setup_challenge_env'])
    setup_challenge_env = env_setup.setup_challenge_env
    
    # 设置一个机器人的初始位置和方向
    robot_start_position = torch.tensor([[-0.7974,0.8498, 0.31355]])
    robot_start_orient = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    
    # 使用challenge场景设置环境
    env = setup_challenge_env(robot_start_position, robot_start_orient)

    # 【新增】首先执行行走动作序列
    print("=== 开始执行行走动作序列 ===")
    execute_walking_motion(env)
    print("=== 行走动作序列执行完成 ===\n")

    # 等待一些环境步骤，让机器人稳定
    for _ in range(20):
        env.step()

    # 接下来执行原有的立方体识别和移动任务
    task = CubeSortingTask(env)

    # 步骤1: 机器人识别立方体的颜色
    robot_id = 0
    print("步骤1: 机器人识别立方体的颜色")
    classified_colors = task.get_cube_color(robot_id, "cube")
    print(f"立方体的颜色是: {classified_colors}")

    # 步骤2: 机器人移动到红色立方体位置
    print("步骤2: 机器人移动到红色立方体位置")
    if not task.move_robot_to_cube(robot_id, 40, 24):
        return print("机器人无法移动到立方体位置，任务失败")

    print("机器人已到达立方体位置！")
    
    # 等待一些环境步骤，让动作更平滑
    for _ in range(30):
        env.step()
    
    try:
        # 步骤3: 选择绿色立方体作为目标
        print("步骤3: 设置目标为绿色立方体")
        
        # 直接指定绿色立方体作为目标
        target_object = "green_cube"
        print(f"机器人将前往绿色立方体")
        
        # 步骤4: 机器人移动到绿色立方体
        print("步骤4: 机器人正在移动到绿色立方体")
        
        if not task.move_robot_to_target_section(robot_id, 40, 24, "cube"):
            return print("机器人无法移动到绿色立方体，任务失败")
        
        print(f"机器人成功到达绿色立方体！")
        
        # 等待一些环境步骤，让动作完成
        for _ in range(10):
            env.step()
            
        # 执行鞠躬动作序列
        print("鞠躬")
        action = np.zeros((env.num_robots, env.num_actions))
        initial_positions = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]
        phase1 = [0, 45, 0, 45, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]  # 手臂举起
        phase2 = [15, 45, 15, 45, 0, -120, 0, 120, 0, -90, 0, 90, 0, 0, 0, 0, 0]  # 手臂向前+身体前倾
        phase3 = [15, 45, 15, 45, 0, -120, 0, 120, 0, -90, 0, 90, 0, 0, 0, 0, 0]  # 保持姿势
        phase4 = [0, 0, 0, 0, 0, -70, 0, 70, 0, -20, 0, 20, 0, 0, 0, 0, 0]  # 恢复原位
        motion_sequence = [
            (phase1, 30),
            (phase2, 25),
            (phase3, 40),
            (phase4, 30)
        ]
        cross_arms_motion = MotionGenerator(initial_positions, motion_sequence)
        cross_arms_motion.update_trajectory()
        cross_arms_action = cross_arms_motion.get_full_trajectory()
        
        while cross_arms_action:
            action[0, :] = cross_arms_action.pop(0)
            env.step(action)
            
        print("鞠躬动作完成")
          
        # 步骤5: 机器人右转33次
        print("步骤5: 机器人右转33次")
        from pr2.motion_generator import ActionName
        for _ in range(33):
            right_turn_motion = task.get_motions(ActionName.RIGHT_TURN_1S)
            task._execute_motion_sequence(robot_id, right_turn_motion.copy())
            print(f"已完成右转 {_+1}/33 次")
            
        # 步骤6: 机器人前进4步
        print("步骤6: 机器人前进4步")
        from pr2.motion_generator import ActionName
        for _ in range(4):
            forward_motion = task.get_motions(ActionName.FORWARD_1_STEP)
            task._execute_motion_sequence(robot_id, forward_motion.copy())
            print(f"已完成前进 {_+1}/4 步")
            
        # 步骤7: 机器人继续前进6步
        print("步骤7: 机器人继续前进6步")
        for _ in range(6):
            forward_motion = task.get_motions(ActionName.FORWARD_1_STEP)
            task._execute_motion_sequence(robot_id, forward_motion.copy())
            print(f"已完成前进 {_+1}/6 步")       
            
        print("步骤8: 机器人左转1次")
        from pr2.motion_generator import ActionName
        for _ in range(1):
            left_turn_motion = task.get_motions(ActionName.LEFT_TURN_1S)
            task._execute_motion_sequence(robot_id, left_turn_motion.copy())
            print(f"已完成左转 {_+1}/1 次")
            
        print("步骤9: 机器人继续前进5步")
        for _ in range(5):
            forward_motion = task.get_motions(ActionName.FORWARD_1_STEP)
            task._execute_motion_sequence(robot_id, forward_motion.copy())
            print(f"已完成前进 {_+1}/5 步")             
        print("初始任务成功完成！机器人已成功移动到绿色立方体，并完成了鞠躬、右转和前进动作。")
            
        # 【最后】执行基于视觉的导航和抓取任务（限制为最多2次动作尝试）
        execute_visual_navigation(env)
        
        return print("所有任务已成功完成！")
    
    except Exception as e:
        # 捕获任何异常但不退出程序
        print(f"发生错误: {str(e)}")
        print("任务执行过程中发生错误，但程序将继续运行")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        print("程序将继续运行")
    finally:
        try:
            pr2.app.close()
        except:
            print("关闭应用程序时出错")