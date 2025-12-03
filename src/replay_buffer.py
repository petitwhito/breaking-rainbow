"""
Experience Replay Buffer
Based on Mnih et al., 2013 (arXiv:1312.5602)
"""

import numpy as np
import random
from collections import deque


class ReplayBuffer:
    """
    Experience Replay Memory for DQN.
    
    Stores transitions (state, action, reward, next_state, done) and 
    samples random minibatches for training. This breaks correlation 
    between consecutive samples and stabilizes training.
    """
    
    def __init__(self, capacity=1_000_000):
        """
        Args:
            capacity: Maximum number of transitions to store (paper uses 1M)
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """
        Add a transition to the replay buffer.
        
        Args:
            state: Current state (4, 84, 84)
            action: Action taken (int)
            reward: Reward received (float)
            next_state: Next state (4, 84, 84)
            done: Whether episode ended (bool)
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """
        Sample a random minibatch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Tuple of batched (states, actions, rewards, next_states, dones)
        """
        # Random sampling without replacement
        batch = random.sample(self.buffer, batch_size)
        
        # Separate the components
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to numpy arrays for efficient processing
        states = np.array(states, dtype=np.uint8)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.uint8)
        dones = np.array(dones, dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return the current size of the buffer."""
        return len(self.buffer)
    
    def is_ready(self, batch_size):
        """Check if buffer has enough samples for a minibatch."""
        return len(self.buffer) >= batch_size

