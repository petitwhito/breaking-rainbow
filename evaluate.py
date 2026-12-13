"""
Evaluation script for trained DQN agent.

Protocol aligned with train.py (patched 2026-12-10):
- epsilon defaults to config.EVAL_EPSILON (0.001), not 0.05, and goes
  through agent.select_action(eval_epsilon=...) instead of a manual
  np.random override, so Noisy Nets and C51 follow the same path.
- Episodes start with the same no-op + fire reset as training, and the
  fire action is replayed after a life is lost.
- Every episode is seeded deterministically (seed + episode index):
  env, NumPy, Python and PyTorch RNGs are seeded, so two runs of this
  script on the same checkpoint give the same scores, and scores are
  comparable with the in-training evaluation in train.py.
- Results can be saved as JSON (--output-json) with the full protocol
  (epsilon, seed, episodes, checkpoint) and per-episode rewards, so a
  reported mean ± std is traceable instead of a lone console line.
"""

import argparse
import json
import random

import numpy as np
import gymnasium as gym
import torch
import ale_py

# Register ALE environments
gym.register_envs(ale_py)

from src.config import DQNConfig
from src.preprocessing import AtariPreprocessor
from src.agent import DQNAgent


def set_seed(seed):
    """Seed every RNG used by evaluation for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_env(env, preprocessor, config, seed=None):
    """Reset with no-op start and fire action, mirroring train.py."""
    obs, _ = env.reset(seed=seed)
    if config.NO_OP_MAX > 0:
        no_op_steps = np.random.randint(1, config.NO_OP_MAX + 1)
        for _ in range(no_op_steps):
            obs, _, _, _, _ = env.step(0)
    obs, _, _, _, _ = env.step(1)  # FIRE
    return preprocessor.reset(obs)


def evaluate_agent(model_path, num_episodes=30, render=False, epsilon=None, seed=42):
    """
    Evaluate a trained DQN agent.

    Args:
        model_path: Path to trained model checkpoint
        num_episodes: Number of episodes to evaluate
        render: Whether to render the environment
        epsilon: Exploration rate for evaluation. Defaults to
            config.EVAL_EPSILON so this script and train.py measure
            the same protocol. Pass 0.05 explicitly for the paper
            protocol (Mnih et al. 2015).
        seed: Base seed; episode i uses seed + i.

    Returns:
        Dictionary with evaluation statistics and the protocol used.
    """
    config = DQNConfig()
    if epsilon is None:
        epsilon = config.EVAL_EPSILON

    set_seed(seed)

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

    print(f"Evaluating for {num_episodes} episodes with epsilon={epsilon} seed={seed}")
    print("-" * 50)
    episode_rewards = []
    episode_lengths = []

    for episode in range(num_episodes):
        ep_seed = seed + episode
        set_seed(ep_seed)
        state = reset_env(env, preprocessor, config, seed=ep_seed)
        episode_reward = 0
        episode_length = 0
        done = False
        lives = 5

        while not done:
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

            # Replay FIRE after losing a life, as in train.py, otherwise
            # the ball stays parked and the episode is not comparable.
            current_lives = info.get('lives', lives)
            if current_lives < lives and not done:
                obs, _, _, _, info = env.step(1)
                lives = current_lives

            state = preprocessor.step(obs)
            episode_reward += total_reward
            episode_length += 1

        episode_rewards.append(float(episode_reward))
        episode_lengths.append(int(episode_length))

        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Reward = {episode_reward:.2f}, Length = {episode_length}")

    stats = {
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'median_reward': float(np.median(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'mean_length': float(np.mean(episode_lengths)),
        'episode_rewards': episode_rewards,
        'protocol': {
            'epsilon': epsilon,
            'seed': seed,
            'num_episodes': num_episodes,
            'env': config.ENV_NAME,
            'no_op_max': config.NO_OP_MAX,
            'fire_on_reset_and_life_loss': True,
            'model_path': model_path,
        },
    }

    print("-" * 50)
    print("Evaluation Results:")
    print(f"  Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"  Median Reward: {stats['median_reward']:.2f}")
    print(f"  Min Reward: {stats['min_reward']:.2f}")
    print(f"  Max Reward: {stats['max_reward']:.2f}")
    print(f"  Mean Episode Length: {stats['mean_length']:.2f}")
    print(f"  Protocol: epsilon={epsilon}, seed={seed}, episodes={num_episodes}")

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
    parser.add_argument('--epsilon', type=float, default=None,
                        help='Exploration rate during evaluation '
                             '(default: config.EVAL_EPSILON; use 0.05 for the paper protocol)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Base seed; episode i uses seed + i (default: 42)')
    parser.add_argument('--output-json', type=str, default=None,
                        help='Save full results (stats + protocol + per-episode rewards) to this JSON file')

    args = parser.parse_args()

    stats = evaluate_agent(
        model_path=args.model_path,
        num_episodes=args.num_episodes,
        render=args.render,
        epsilon=args.epsilon,
        seed=args.seed
    )

    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        print(f"Results saved to {args.output_json}")


if __name__ == '__main__':
    main()
