import gymnasium as gym
import torch

import pr2
from pr2.models.rl.algo import OnPolicyRunner
from pr2.pathcfg import DataPath, load_config

"""
This script demonstrates how to train a robot to walk using the Proximal Policy
Be note that RL training is using a different urdf file for the robot.
Here we fixed all upper body joints including arms to simplify the training process.
Check the urdf file in data/agent/urdf/biped_Aelos_rl/urdf

Usage:
    - To run in training mode with headless simulation (no GUI, faster option):
        python tutorials/model/rl/reinforcement_learning.py --mode train --headless
    - To run in training mode with GUI:
        python tutorials/model/rl/reinforcement_learning.py --mode train
    - To run in play mode (inference):
        python tutorials/model/rl/reinforcement_learning.py --mode play

Check the training progress in TensorBoard:
    - Run the following command in a new terminal:
        tensorboard --logdir output/rl
    - Open your browser and navigate to http://localhost:6006
    - Check the "mean_episode_length" and "mean_reward" graphs under "Train" session
      when those two graphs are stable and not increasing, the training is generally considered as a stable policy.
      But still need to play the policy to check the performance.
    - You can also check each reward graphs to tune specific reward functions accordingly.

Note: The training process may take a long time to complete.
      You can stop the training at any time by pressing Ctrl+C.
      To optimize the training process, you can adjust the training configurations:
      1. data/models/rl/rl_env_cfg.yaml: modify weights of the reward functions and other settings.
      2. data/models/rl/biped_aelos_cfg.yaml: modify the robot joint stiffness and damping.
      To check your own policy, please check function play() in this script to change the model path.
"""


def train(ppo_runner):
    """
    This function loads robot, environment, and training configurations,
    initializes the training environment, and trains the model using the
    Proximal Policy Optimization (PPO) algorithm. The trained model is saved
    to the specified path.

    Steps:
        1. Loads configuration files for the robot, environment, and training.
        2. Creates a custom Gym environment and loads the robot configuration.
        3. Initializes an on-policy runner using the PPO algorithm with
            GPU acceleration.
        4. Executes the training loop for 500 iterations without randomizing
            episode lengths.
        5. Saves your customed trained model to the specified path.
    """
    ppo_runner.learn(num_iterations=500, randomize_episode_length=False)
    ppo_runner.save(f"{DataPath.rl}/my_model.pt")


def play(env, ppo_runner):
    """
    This function loads and runs the pre-trained model in the PR2 environment
    to perform walk actions based on the learned policy.

    Args:
        env (Gym environment): The pr2 environment.
        ppo_runner (OnPolicyRunner): The trained PPO runner used for inference.

    """
    # disable logging for play mode
    ppo_runner.clear_log_dir()

    # Load the pre-trained model
    # if you want to load the model you trained from the output path, use the following line
    # ppo_runner.load(f"{OutputPath.rl}/YOUR_MODEL_NAME.pt")
    ppo_runner.load(f"{DataPath.rl}/pretrained_model.pt")
    inference_policy = ppo_runner.get_inference_policy()

    # Reset the environment to begin a new episode
    obs, _ = env.reset()
    env.commands[:, 0] = 0.01
    env.commands[:, 1] = 0.0
    env.commands[:, 2] = 0.0
    env.commands[:, 3] = 0.0

    done = torch.zeros(obs.shape[0], dtype=torch.bool)

    while not done.all() and pr2.app.is_running:
        action = inference_policy(obs)
        obs, _, _, done, _ = env.step(action)
        if env.is_stopped:
            break


def main():
    """
    This function determines whether to run training or play (inference) mode
    based on the command-line argument `--mode`. The available modes are:

    - **train**: Runs the Proximal Policy Optimization (PPO) training loop to
    train the model.
    - **play**: Loads the trained model and runs inference in the environment.

    Additionally, the `--headless` flag can be used to run the simulation
    without a graphical user interface.
    """
    # Load configuration files for robot, environment, and training
    robot_cfg = load_config(f"{DataPath.rl}/biped_aelos_cfg.yaml")
    env_cfg = load_config(f"{DataPath.rl}/rl_env_cfg.yaml")
    train_cfg = load_config(f"{DataPath.rl}/train_cfg.yaml")
    # Create the environment and load the robot configuration
    env = gym.make("demo-Walk", config=env_cfg)
    env.load_robot(robot_cfg)
    ppo_runner = OnPolicyRunner(env, train_cfg, device="cuda:0")
    # Determine whether to train or play based on the mode argument
    if pr2.args.mode == "train":
        train(ppo_runner)
    elif pr2.args.mode == "play":
        play(env, ppo_runner)


if __name__ == "__main__":
    main()
    pr2.app.close()
