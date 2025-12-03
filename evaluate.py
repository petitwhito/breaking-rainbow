"""
Evaluation script for trained DQN agent
"""

import argparse
import numpy as np
import gymnasium as gym
import torch
import ale_py

# Register ALE environments
gym.register_envs(ale_py)

from src.config import DQNConfig
from src.preprocessing import AtariPreprocessor
from src.agent import DQNAgent


def evaluate_agent(model_path, num_episodes=30, render=False, epsilon=0.05):
    """
    Evaluate a trained DQN agent.
    
    Args:
        model_path: Path to trained model checkpoint
        num_episodes: Number of episodes to evaluate
        render: Whether to render the environment
        epsilon: Exploration rate for evaluation (paper uses 0.05)
    
    Returns:
        Dictionary with evaluation statistics
    """
    config = DQNConfig()
    
    if render:
        env = gym.make(config.ENV_NAME, render_mode='human', frameskip=1, repeat_action_probability=0.0)
    else:
        env = gym.make(config.ENV_NAME, frameskip=1, repeat_action_probability=0.0)
    
    num_actions = env.action_space.n
    
    preprocessor = AtariPreprocessor(
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        num_frames=config.FRAME_STACK
    )
    agent = DQNAgent(num_actions, config)
    print(f"Loading model from: {model_path}")
    agent.load(model_path)
    agent.q_network.eval()
    
    print(f"Evaluating for {num_episodes} episodes with epsilon={epsilon}")
    print("-" * 50)
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        state = preprocessor.reset(obs)
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            if np.random.random() < epsilon:
                action = np.random.randint(0, num_actions)
            
            # Execute action with frame-skip
            total_reward = 0
            for _ in range(config.FRAME_SKIP):
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated
                if done:
                    break
            
            state = preprocessor.step(obs)
            episode_reward += total_reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Reward = {episode_reward:.2f}, Length = {episode_length}")
    
    stats = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
    }
    
    print("-" * 50)
    print("Evaluation Results:")
    print(f"  Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"  Min Reward: {stats['min_reward']:.2f}")
    print(f"  Max Reward: {stats['max_reward']:.2f}")
    print(f"  Mean Episode Length: {stats['mean_length']:.2f}")
    
    env.close()
    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Evaluate trained DQN agent')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--num-episodes', type=int, default=30,
                        help='Number of episodes to evaluate (default: 30)')
    parser.add_argument('--render', action='store_true',
                        help='Render the environment')
    parser.add_argument('--epsilon', type=float, default=0.05,
                        help='Exploration rate during evaluation (default: 0.05)')
    
    args = parser.parse_args()
    
    evaluate_agent(
        model_path=args.model_path,
        num_episodes=args.num_episodes,
        render=args.render,
        epsilon=args.epsilon
    )


if __name__ == '__main__':
    main()

