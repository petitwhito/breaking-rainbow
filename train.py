"""
Training script for DQN on Atari Breakout
Based on Mnih et al., 2013 (arXiv:1312.5602)
"""

import csv
import json
import os
import random
import time
import numpy as np
import gymnasium as gym
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import ale_py
from datetime import datetime

# Register ALE environments
gym.register_envs(ale_py)

torch.set_float32_matmul_precision('high')

from src.config import DQNConfig
from src.preprocessing import AtariPreprocessor
from src.agent import DQNAgent


def set_seed(seed):
    """Seed every RNG used by training/evaluation for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """Handles the training loop for DQN agent."""
    
    def __init__(self, config, output_dir=None, run_name=None):
        self.config = config
        # Ablation support: isolate every artifact of a run under output_dir
        # so multi-seed runs never overwrite each other's logs/checkpoints.
        self.output_dir = output_dir
        self.run_name = run_name
        if output_dir:
            self.log_dir = os.path.join(output_dir, 'logs')
            self.checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        else:
            self.log_dir = 'logs'
            self.checkpoint_dir = 'checkpoints'
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Create environment
        self.env = gym.make(config.ENV_NAME, frameskip=1, repeat_action_probability=0.0)
        self.num_actions = self.env.action_space.n
        
        # Create preprocessor and agent
        self.preprocessor = AtariPreprocessor(
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            num_frames=config.FRAME_STACK
        )

        # Evaluation gets its OWN env + preprocessor. Sharing them with
        # training corrupts both: evaluate() overwrites the training
        # frame stack / previous_frame, and training resumes from an
        # env state left at the end of an eval episode.
        self.eval_env = gym.make(config.ENV_NAME, frameskip=1, repeat_action_probability=0.0)
        self.eval_preprocessor = AtariPreprocessor(
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            num_frames=config.FRAME_STACK
        )
        self.best_eval_reward = float('-inf')
        self.agent = DQNAgent(self.num_actions, config)
        
        # Logging
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Text log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = open(os.path.join(self.log_dir, f'training_{timestamp}.log'), 'w')
        # Machine-readable evaluation log: one row per evaluation, the input
        # of the ablation AUC comparison (ablation_runner.py aggregate).
        self.eval_csv_path = (os.path.join(output_dir, 'eval.csv')
                              if output_dir else os.path.join('logs', 'eval.csv'))
        self._eval_csv_file = open(self.eval_csv_path, 'w', newline='')
        self._eval_csv_writer = csv.writer(self._eval_csv_file)
        self._eval_csv_writer.writerow(
            ['step', 'eval_mean', 'eval_std', 'eval_episodes',
             'eval_epsilon', 'seed'])
        self._eval_csv_file.flush()
        
        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []
    
    def log(self, message):
        """Log message to both console and file."""
        print(message)
        self.log_file.write(message + '\n')
        self.log_file.flush()
        
    def _reset_env(self, env=None, preprocessor=None, seed=None):
        """Reset an environment with no-op start and fire action."""
        env = self.env if env is None else env
        preprocessor = self.preprocessor if preprocessor is None else preprocessor
        obs, _ = env.reset(seed=seed)

        if self.config.NO_OP_MAX > 0:
            no_op_steps = np.random.randint(1, self.config.NO_OP_MAX + 1)
            for _ in range(no_op_steps):
                obs, _, _, _, _ = env.step(0)

        obs, _, _, _, _ = env.step(1)
        return preprocessor.reset(obs)

    def train(self, resume_from_frame=0):
        """Main training loop."""
        self.log(f"Training Rainbow DQN on {self.config.ENV_NAME}")
        self.log(f"Device: {self.agent.device}")
        self.log(f"Total agent steps: {self.config.TOTAL_FRAMES:,} ({self.config.TOTAL_FRAMES * self.config.FRAME_SKIP:,} real frames)")
        self.log(f"Components: Double={self.config.USE_DOUBLE_DQN}, Dueling={self.config.USE_DUELING}, PER={self.config.USE_PER}, C51={self.config.USE_C51}")
        if self.config.USE_C51:
            self.log(f"C51: {self.config.NUM_ATOMS} atoms, V=[{self.config.V_MIN}, {self.config.V_MAX}]")
        self.log(f"N-step={self.config.N_STEP}, NoisyNet={self.config.USE_NOISY_NETS}")
        self.log("-" * 50)
        
        episode_num = 0
        total_frames = resume_from_frame
        real_frames = total_frames * self.config.FRAME_SKIP
        frame_in_episode = 0
        episode_reward = 0
        lives = 5  # Breakout starts with 5 lives
        
        # Initial Reset
        state = self._reset_env()
        
        start_time = time.time()
        
        while total_frames < self.config.TOTAL_FRAMES:
            # Select action
            action = self.agent.select_action(state, training=True)
            
            # Execute action with frame-skip
            total_reward = 0
            done = False
            info = {}
            for _ in range(self.config.FRAME_SKIP):
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                done = terminated or truncated
                if done:
                    break
            
            current_lives = info.get('lives', lives)
            if current_lives < lives and not done:
                obs, _, _, _, info = self.env.step(1)
                lives = current_lives
            
            # Preprocess next state
            next_state = self.preprocessor.step(obs)
            
            # Store transition
            self.agent.store_transition(state, action, total_reward, next_state, done)
            
            # Update statistics
            episode_reward += total_reward
            frame_in_episode += 1
            total_frames += 1
            real_frames += self.config.FRAME_SKIP
            self.agent.update_frame_count()
            self.agent.update_epsilon()
            
            # Training step
            if total_frames >= self.config.TRAINING_START and \
               total_frames % self.config.UPDATE_FREQUENCY == 0:
                loss = self.agent.train_step()
                if loss is not None and total_frames % self.config.LOG_INTERVAL == 0:
                    self.writer.add_scalar('train/loss', loss, total_frames)
            
            # Update target network
            if total_frames % self.config.TARGET_UPDATE_FREQUENCY == 0:
                self.agent.update_target_network()
            
            # Logging
            if total_frames % self.config.LOG_INTERVAL == 0:
                elapsed = time.time() - start_time
                fps = (total_frames - resume_from_frame) / (elapsed + 1e-6) # Avoid div by zero
                
                recent_rewards = self.episode_rewards[-100:] if self.episode_rewards else [0]
                mean_reward = np.mean(recent_rewards)
                
                if self.config.USE_NOISY_NETS:
                    model = getattr(self.agent.q_network, '_orig_mod', self.agent.q_network)
                    explore_val = 0.0
                    for m in model.modules():
                        if hasattr(m, 'weight_sigma'):
                            explore_val = m.weight_sigma.abs().mean().item()
                            break
                    explore_str = f"Sigma {explore_val:.4f}"
                else:
                    explore_str = f"Eps {self.agent.epsilon:.3f}"
                
                log_msg = (f"Step {total_frames:,} | "
                          f"Ep {episode_num} | "
                          f"{explore_str} | "
                          f"Buf {len(self.agent.replay_buffer):,} | "
                          f"FPS {fps:.0f} | "
                          f"R(100) {mean_reward:.2f}")
                self.log(log_msg)
                
                self.writer.add_scalar('train/fps', fps, total_frames)
                self.writer.add_scalar('train/mean_reward_100ep', mean_reward, total_frames)
            
            # Save checkpoint
            if total_frames % self.config.SAVE_INTERVAL == 0:
                checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_{total_frames}.pth')
                self.agent.save(checkpoint_path)
                self.log(f"Checkpoint saved: {checkpoint_path}")
            
            # Evaluation
            if total_frames % self.config.EVAL_INTERVAL == 0:
                eval_mean, eval_std = self.evaluate(seed=getattr(self.config, 'SEED', None))
                self.writer.add_scalar('eval/mean_reward', eval_mean, total_frames)
                self.writer.add_scalar('eval/std_reward', eval_std, total_frames)
                self.log(f"Evaluation at {total_frames:,} steps: {eval_mean:.2f} +- {eval_std:.2f} "
                         f"({self.config.EVAL_EPISODES} episodes, eps={self.config.EVAL_EPSILON})")
                self._eval_csv_writer.writerow(
                    [total_frames, f"{eval_mean:.4f}", f"{eval_std:.4f}",
                     self.config.EVAL_EPISODES, self.config.EVAL_EPSILON,
                     getattr(self.config, 'SEED', '')])
                self._eval_csv_file.flush()
                if eval_mean > self.best_eval_reward:
                    self.best_eval_reward = eval_mean
                    best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
                    self.agent.save(best_path)
                    self.log(f"New best eval: {eval_mean:.2f} -> {best_path}")
            
            if done:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(frame_in_episode)
                self.writer.add_scalar('train/episode_reward', episode_reward, episode_num)
                
                episode_num += 1
                episode_reward = 0
                frame_in_episode = 0
                state = self._reset_env()
                lives = 5
            else:
                state = next_state
        
        # Final save
        final_path = os.path.join(self.checkpoint_dir, 'final_model.pth')
        self.agent.save(final_path)
        self.log("Training complete!")
        self.log(f"Final model saved: {final_path}")
        
        # Training summary
        training_time = time.time() - start_time
        max_reward = max(self.episode_rewards) if self.episode_rewards else 0
        mean_reward = np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0
        
        self.log("-" * 50)
        self.log("Training Summary:")
        self.log(f"  Total episodes: {episode_num}")
        self.log(f"  Total frames: {total_frames:,}")
        self.log(f"  Mean reward (last 100 ep): {mean_reward:.2f}")
        self.log(f"  Max episode reward: {max_reward:.2f}")
        self.log(f"  Training time: {training_time:.2f}s")
        
        self.writer.close()
        self.log_file.close()
        self._eval_csv_file.close()
        self.env.close()
        self.eval_env.close()
    
    def evaluate(self, seed=None):
        """Evaluate on the dedicated eval env. Returns (mean, std).

        Uses config.EVAL_EPSILON (previously unused) so the in-training
        protocol matches the documented one, and seeds each episode
        deterministically when a base seed is given.
        """
        self.agent.q_network.eval()
        eval_rewards = []

        for ep in range(self.config.EVAL_EPISODES):
            ep_seed = None if seed is None else seed + ep
            state = self._reset_env(self.eval_env, self.eval_preprocessor, seed=ep_seed)
            episode_reward = 0
            done = False
            lives = 5

            while not done:
                action = self.agent.select_action(
                    state, training=False, eval_epsilon=self.config.EVAL_EPSILON
                )

                total_reward = 0
                info = {}
                for _ in range(self.config.FRAME_SKIP):
                    obs, reward, terminated, truncated, info = self.eval_env.step(action)
                    total_reward += reward
                    done = terminated or truncated
                    if done:
                        break

                current_lives = info.get('lives', lives)
                if current_lives < lives and not done:
                    obs, _, _, _, info = self.eval_env.step(1)
                    lives = current_lives

                state = self.eval_preprocessor.step(obs)
                episode_reward += total_reward

            eval_rewards.append(episode_reward)

        self.agent.q_network.train()
        return float(np.mean(eval_rewards)), float(np.std(eval_rewards))



def parse_set_value(raw):
    """Parse a --set value: true/false -> bool, then int, then float, else str."""
    low = raw.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def apply_set_overrides(config, pairs):
    """Apply KEY=VALUE overrides to a DQNConfig instance.

    Unknown keys raise SystemExit: a typo must fail loudly instead of
    silently training the wrong ablation variant.
    """
    applied = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got: {pair!r}")
        key, raw = pair.split("=", 1)
        key = key.strip()
        if not hasattr(config, key):
            raise SystemExit(
                f"--set {key}: not a DQNConfig attribute. "
                f"Check the spelling against src/config.py.")
        value = parse_set_value(raw)
        setattr(config, key, value)
        applied[key] = value
    return applied


def dump_run_config(config, output_dir, run_name, seed, applied):
    """Write run_config.json: full effective config of the run."""
    if not output_dir:
        return None
    snapshot = {k: getattr(config, k) for k in dir(config)
                if k.isupper() and not k.startswith('_')}
    payload = {
        "run_name": run_name,
        "seed": seed,
        "overrides": applied,
        "config": {k: (v if isinstance(v, (int, float, bool, str)) else str(v))
                   for k, v in sorted(snapshot.items())},
    }
    path = os.path.join(output_dir, "run_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--frames', type=int, default=None, help='Override TOTAL_FRAMES')
    parser.add_argument('--eval-episodes', type=int, default=None)
    parser.add_argument('--eval-epsilon', type=float, default=None)
    parser.add_argument('--set', action='append', default=[],
                        metavar='KEY=VALUE',
                        help='Override any DQNConfig attribute, e.g. '
                             '--set USE_PER=false --set N_STEP=3')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Isolate logs/checkpoints/eval.csv of this run '
                             'under this directory')
    parser.add_argument('--run-name', type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    if torch.cuda.is_available():
        cudnn.benchmark = True
    
    config = DQNConfig()
    config.SEED = args.seed
    if args.frames is not None:
        config.TOTAL_FRAMES = args.frames
    if args.eval_episodes is not None:
        config.EVAL_EPISODES = args.eval_episodes
    if args.eval_epsilon is not None:
        config.EVAL_EPSILON = args.eval_epsilon
    applied = apply_set_overrides(config, args.set)
    # Dedicated flags win over --set for the fields they cover.
    config.SEED = args.seed
    if args.frames is not None:
        config.TOTAL_FRAMES = args.frames
    if args.eval_episodes is not None:
        config.EVAL_EPISODES = args.eval_episodes
    if args.eval_epsilon is not None:
        config.EVAL_EPSILON = args.eval_epsilon
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    dump_run_config(config, args.output_dir, args.run_name, args.seed, applied)
    trainer = Trainer(config, output_dir=args.output_dir,
                      run_name=args.run_name)
    if applied:
        trainer.log(f"Config overrides (--set): {applied}")
    trainer.log(f"Seed: {args.seed} | eval episodes: {config.EVAL_EPISODES} | eval epsilon: {config.EVAL_EPSILON}")
    
    if args.resume:
        trainer.agent.load(args.resume)
        try:
            resume_frame = int(args.resume.split('_')[-1].replace('.pth', ''))
            trainer.agent.frame_count = resume_frame
        except:
            pass
    
    trainer.train(resume_from_frame=0 if not args.resume else trainer.agent.frame_count)


if __name__ == '__main__':
    main()