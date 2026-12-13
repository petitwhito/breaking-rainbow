"""
DQN Agent with Rainbow components.
Supports: Double DQN, Dueling, PER, N-step, NoisyNet, C51
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

from src.network import CategoricalDQN, DQN
from src.replay_buffer import ReplayBuffer
from src.prioritized_replay_buffer import PrioritizedReplayBuffer


class DQNAgent:
    def __init__(self, num_actions, config):
        self.num_actions = num_actions
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
        
        # Use C51 if enabled, otherwise standard DQN
        if config.USE_C51:
            NetworkClass = CategoricalDQN
            network_kwargs = {
                'input_channels': config.FRAME_STACK,
                'num_actions': num_actions,
                'num_atoms': config.NUM_ATOMS,
                'v_min': config.V_MIN,
                'v_max': config.V_MAX,
                'dueling': config.USE_DUELING,
                'noisy': config.USE_NOISY_NETS,
                'std_init': config.NOISY_STD_INIT
            }
        else:
            NetworkClass = DQN
            network_kwargs = {
                'input_channels': config.FRAME_STACK,
                'num_actions': num_actions,
                'dueling': config.USE_DUELING,
                'noisy': config.USE_NOISY_NETS,
                'std_init': config.NOISY_STD_INIT
            }
        
        self.q_network = NetworkClass(**network_kwargs).to(self.device)
        self.target_network = NetworkClass(**network_kwargs).to(self.device)
        
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # C51 specific: precompute support
        if config.USE_C51:
            self.support = torch.linspace(config.V_MIN, config.V_MAX, config.NUM_ATOMS).to(self.device)
            self.delta_z = (config.V_MAX - config.V_MIN) / (config.NUM_ATOMS - 1)
        
        # torch.compile (disabled for C51/NoisyNet due to dynamic shapes)
        import sys
        if sys.platform != "win32" and not config.USE_NOISY_NETS and not config.USE_C51:
            try:
                self.q_network = torch.compile(self.q_network, mode="reduce-overhead")
                print("torch.compile enabled")
            except Exception as e:
                print(f"torch.compile skipped: {e}")
        
        self.use_amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=config.LEARNING_RATE,
            eps=config.ADAM_EPSILON
        )
        
        if not config.USE_C51:
            if config.USE_PER:
                self.criterion = nn.SmoothL1Loss(reduction='none')
            else:
                self.criterion = nn.SmoothL1Loss()
        
        if config.USE_PER:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config.REPLAY_MEMORY_SIZE,
                alpha=config.PER_ALPHA,
                beta_start=config.PER_BETA_START,
                beta_frames=config.PER_BETA_FRAMES,
                epsilon=config.PER_EPSILON
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=config.REPLAY_MEMORY_SIZE)
        
        if config.N_STEP > 1:
            self.n_step_buffer = deque(maxlen=config.N_STEP)
            self.n_step_discount = config.GAMMA ** config.N_STEP
        else:
            self.n_step_buffer = None
            self.n_step_discount = config.GAMMA
            
        self.frame_count = 0
        self.epsilon = config.EPSILON_START

    def select_action(self, state, training=True, eval_epsilon=None):
        if self.config.USE_NOISY_NETS:
            with torch.no_grad():
                if training:
                    self.q_network.reset_noise()
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                if self.config.USE_C51:
                    q_values = self.q_network.get_q_values(state_tensor)
                else:
                    q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()
        else:
            # Epsilon-greedy
            if training:
                if np.random.random() < self.epsilon:
                    return np.random.randint(0, self.num_actions)
            elif eval_epsilon is not None:
                if np.random.random() < eval_epsilon:
                    return np.random.randint(0, self.num_actions)
            
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                if self.config.USE_C51:
                    q_values = self.q_network.get_q_values(state_tensor)
                else:
                    q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()
    
    def update_epsilon(self):
        # Derive epsilon from frame_count (not from the previous epsilon
        # value) so a resumed run keeps the schedule position it had
        # reached instead of restarting exploration at EPSILON_START.
        decay = (self.config.EPSILON_START - self.config.EPSILON_END) / self.config.EPSILON_DECAY_FRAMES
        self.epsilon = max(self.config.EPSILON_END,
                           self.config.EPSILON_START - decay * self.frame_count)
    
    def store_transition(self, state, action, reward, next_state, done):
        if self.config.REWARD_CLIP:
            reward = np.clip(reward, -1, 1)
        
        if self.config.N_STEP == 1:
            self.replay_buffer.push(state, action, reward, next_state, done)
            return
        
        self.n_step_buffer.append((state, action, reward, next_state, done))
        
        if len(self.n_step_buffer) < self.config.N_STEP:
            if not done:
                return
            else:
                while len(self.n_step_buffer) > 0:
                    self._push_n_step_transition()
                    self.n_step_buffer.popleft()
                return

        self._push_n_step_transition()
        
        if done:
            self.n_step_buffer.popleft()
            while len(self.n_step_buffer) > 0:
                self._push_n_step_transition()
                self.n_step_buffer.popleft()

    def _push_n_step_transition(self):
        state, action = self.n_step_buffer[0][:2]
        cumulative_reward = 0.0
        for idx, (_, _, reward, _, _) in enumerate(self.n_step_buffer):
            cumulative_reward += (self.config.GAMMA ** idx) * reward
            
        final_state = self.n_step_buffer[-1][3]
        is_done = any([t[4] for t in self.n_step_buffer])
        
        if is_done:
            for t in self.n_step_buffer:
                if t[4]:
                    final_state = t[3]
                    break

        self.replay_buffer.push(state, action, cumulative_reward, final_state, is_done)
    
    def train_step(self):
        if len(self.replay_buffer) < self.config.BATCH_SIZE:
            return None
        
        if self.config.USE_PER:
            states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample(self.config.BATCH_SIZE)
            weights = torch.from_numpy(weights).float().to(self.device)
        else:
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.config.BATCH_SIZE)
            indices = None
        
        states = torch.from_numpy(states).to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        next_states = torch.from_numpy(next_states).to(self.device)
        dones = torch.from_numpy(dones).float().to(self.device)
        
        self.optimizer.zero_grad()
        
        if self.config.USE_NOISY_NETS:
            self.q_network.reset_noise()
        
        dtype = torch.bfloat16 if self.use_amp else torch.float32
        
        with torch.autocast(device_type='cuda', dtype=dtype, enabled=self.use_amp):
            if self.config.USE_C51:
                loss, td_errors = self._compute_c51_loss(
                    states, actions, rewards, next_states, dones
                )
            else:
                loss, td_errors = self._compute_dqn_loss(
                    states, actions, rewards, next_states, dones
                )
            
            # Apply PER weights
            if self.config.USE_PER:
                if self.config.USE_C51:
                    loss = (loss * weights).mean()
                else:
                    loss = (loss * weights).mean()
                self.replay_buffer.update_priorities(indices, td_errors)
            else:
                if self.config.USE_C51:
                    loss = loss.mean()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.GRAD_CLIP)
        self.optimizer.step()
        
        return loss.item()
    
    def _compute_dqn_loss(self, states, actions, rewards, next_states, dones):
        """Standard DQN loss with optional Double DQN."""
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            if self.config.USE_DOUBLE_DQN:
                next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q_values = self.target_network(next_states).max(1)[0]
            
            target_q_values = rewards + (1 - dones) * self.n_step_discount * next_q_values
        
        td_errors = (current_q_values - target_q_values).detach().abs().cpu().numpy()
        
        if self.config.USE_PER:
            loss = self.criterion(current_q_values, target_q_values)
        else:
            loss = self.criterion(current_q_values, target_q_values)
        
        return loss, td_errors
    
    def _compute_c51_loss(self, states, actions, rewards, next_states, dones):
        """C51 Distributional Loss (KL Divergence)."""
        batch_size = states.size(0)
        
        log_probs = self.q_network(states)
        log_probs_a = log_probs[range(batch_size), actions]
        
        with torch.no_grad():
            if self.config.USE_DOUBLE_DQN:
                next_q_values = self.q_network.get_q_values(next_states)
                next_actions = next_q_values.argmax(dim=1)
                next_log_probs = self.target_network(next_states)
                next_probs = next_log_probs.exp()
                next_probs_a = next_probs[range(batch_size), next_actions]
            else:
                next_q_values = self.target_network.get_q_values(next_states)
                next_actions = next_q_values.argmax(dim=1)
                next_log_probs = self.target_network(next_states)
                next_probs = next_log_probs.exp()
                next_probs_a = next_probs[range(batch_size), next_actions]
            
            Tz = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.n_step_discount * self.support.unsqueeze(0)
            Tz = Tz.clamp(self.config.V_MIN, self.config.V_MAX)
            
            b = (Tz - self.config.V_MIN) / self.delta_z
            l = b.floor().long()
            u = b.ceil().long()
            
            l[(u > 0) * (l == u)] -= 1
            u[(l < (self.config.NUM_ATOMS - 1)) * (l == u)] += 1
            
            m = torch.zeros(batch_size, self.config.NUM_ATOMS, device=self.device)
            offset = torch.linspace(0, (batch_size - 1) * self.config.NUM_ATOMS, batch_size).long()
            offset = offset.unsqueeze(1).expand(batch_size, self.config.NUM_ATOMS).to(self.device)
            
            m.view(-1).index_add_(0, (l + offset).view(-1), (next_probs_a * (u.float() - b)).view(-1))
            m.view(-1).index_add_(0, (u + offset).view(-1), (next_probs_a * (b - l.float())).view(-1))
        
        loss = -(m * log_probs_a).sum(dim=1)
        
        with torch.no_grad():
            current_q = self.q_network.get_q_values(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            target_q = (m * self.support.unsqueeze(0)).sum(dim=1)
            td_errors = (current_q - target_q).abs().cpu().numpy()
        
        return loss, td_errors
    
    def update_target_network(self):
        state_dict = self.q_network.state_dict()
        clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        self.target_network.load_state_dict(clean_state_dict)
    
    def update_frame_count(self):
        self.frame_count += 1
    
    def save(self, path):
        state_dict = self.q_network.state_dict()
        clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        torch.save({
            'q_network_state_dict': clean_state_dict,
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'frame_count': self.frame_count,
            'epsilon': self.epsilon,
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        
        # Handle loading into compiled model
        model = getattr(self.q_network, '_orig_mod', self.q_network)
        model.load_state_dict(checkpoint['q_network_state_dict'])
        
        if 'target_network_state_dict' in checkpoint:
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        else:
            self.target_network.load_state_dict(checkpoint['q_network_state_dict'])
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.frame_count = checkpoint['frame_count']
        if 'epsilon' in checkpoint:
            self.epsilon = checkpoint['epsilon']
