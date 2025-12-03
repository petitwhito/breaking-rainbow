"""
Script to record videos/GIFs of trained DQN agent playing Breakout
"""

import argparse
import numpy as np
import gymnasium as gym
import torch
import ale_py
from pathlib import Path

gym.register_envs(ale_py)

from src.config import DQNConfig
from src.preprocessing import AtariPreprocessor
from src.agent import DQNAgent


def record_episodes(model_path, num_episodes=5, output_dir="videos", epsilon=0.05, 
                    fps=90, max_steps=10000):
    """
    Record videos of the agent playing.
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Load configuration
    config = DQNConfig()
    
    env = gym.make(
        config.ENV_NAME,
        render_mode="rgb_array",
        frameskip=1,
        repeat_action_probability=0.0
    )
    
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(output_path),
        episode_trigger=lambda x: True,  # Record all episodes
        name_prefix="breakout-double-dqn",
        fps=fps
    )
    
    num_actions = env.action_space.n
    
    # Create preprocessor and agent
    preprocessor = AtariPreprocessor(
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        num_frames=config.FRAME_STACK
    )
    
    agent = DQNAgent(num_actions, config)
    
    # Load trained model
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=agent.device)
    clean_state_dict = checkpoint['q_network_state_dict']
    model_to_load_into = agent.q_network._orig_mod if hasattr(agent.q_network, '_orig_mod') else agent.q_network
    model_to_load_into.load_state_dict(clean_state_dict)
    agent.q_network.eval()
    
    print(f"Recording {num_episodes} episodes to {output_dir}/")
    print(f"Epsilon: {epsilon}")
    print("-" * 50)
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        
        if config.NO_OP_MAX > 0:
            no_op_steps = np.random.randint(0, config.NO_OP_MAX + 1)
            for _ in range(no_op_steps):
                obs, _, _, _, _ = env.step(0)

        # Fire to start
        obs, _, _, _, _ = env.step(1)
        state = preprocessor.reset(obs)
        episode_reward = 0
        done = False
        steps = 0
        lives = 5
        
        while not done and steps < max_steps:
            # Select action
            action = agent.select_action(state, training=False, eval_epsilon=epsilon)
            
            # Execute action with frame-skip
            total_reward = 0
            info = {}
            for _ in range(config.FRAME_SKIP):
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
                if done:
                    break
            
            # Fire after losing a life
            current_lives = info.get('lives', lives)
            if current_lives < lives and not done:
                obs, _, _, _, info = env.step(1)
                lives = current_lives
            
            state = preprocessor.step(obs)
            episode_reward += total_reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Reward = {episode_reward:.2f}, Steps = {steps}")
    
    env.close()
    
    print("-" * 50)
    print(f"Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Videos saved in: {output_dir}/")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--num-episodes', type=int, default=5)
    parser.add_argument('--output-dir', type=str, default='videos')
    parser.add_argument('--epsilon', type=float, default=0.01)
    parser.add_argument('--fps', type=int, default=30)
    
    args = parser.parse_args()
    
    record_episodes(
        model_path=args.model_path,
        num_episodes=args.num_episodes,
        output_dir=args.output_dir,
        epsilon=args.epsilon,
        fps=args.fps
    )


if __name__ == '__main__':
    main()