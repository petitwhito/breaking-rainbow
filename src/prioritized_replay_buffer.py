"""
Prioritized Experience Replay Buffer
Based on Schaul et al., 2015 (arXiv:1511.05952)
"""
import numpy as np
from .sumtree import SumTree


class PrioritizedReplayBuffer:
    """
    Experience replay buffer that samples transitions based on their priority.
    Priorities are based on TD error - transitions with higher error are sampled more often.
    """
    
    # Hyperparameters from paper (can be overridden in __init__)
    ALPHA = 0.6  # How much prioritization to use (0 = uniform, 1 = full priority) - as per PER paper
    BETA_START = 0.4  # Initial importance sampling weight
    BETA_FRAMES = 1_000_000  # Frames over which to anneal beta to 1.0
    EPSILON = 1e-6  # Small constant to avoid zero priority
    
    def __init__(self, capacity, alpha=None, beta_start=None, beta_frames=None, epsilon=None):
        """
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (default: class ALPHA)
            beta_start: Initial importance sampling weight (default: class BETA_START)
            beta_frames: Frames to anneal beta (default: class BETA_FRAMES)
            epsilon: Small constant for priority (default: class EPSILON)
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.max_priority = 1.0
        self.frame_count = 0
        # Ablation fix (run A): max_priority used to be monotone historical,
        # so one early TD-error spike fixed the insertion priority of every
        # later transition. It is now recomputed from the tree leaves,
        # throttled so the O(capacity) scan stays negligible.
        self._updates_since_max_recompute = 0
        self.MAX_RECOMPUTE_EVERY = 100  # update_priorities() calls
        
        # Allow overriding hyperparameters
        self.ALPHA = alpha if alpha is not None else self.ALPHA
        self.BETA_START = beta_start if beta_start is not None else self.BETA_START
        self.BETA_FRAMES = beta_frames if beta_frames is not None else self.BETA_FRAMES
        self.EPSILON = epsilon if epsilon is not None else self.EPSILON
    
    def _get_beta(self):
        """
        Calculate current beta value (annealed from BETA_START to 1.0).
        
        Returns:
            Current beta value for importance sampling
        """
        return min(1.0, self.BETA_START + self.frame_count * (1.0 - self.BETA_START) / self.BETA_FRAMES)
    
    def push(self, state, action, reward, next_state, done):
        """
        Add experience to buffer with maximum priority (ensures new experiences are sampled).
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode termination flag
        """
        experience = (state, action, reward, next_state, done)
        self.tree.add(self.max_priority, experience)
    
    def sample(self, batch_size):
        """
        Sample batch of experiences based on priorities.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            tuple: (states, actions, rewards, next_states, dones, indices, weights)
                - indices: Tree indices for updating priorities
                - weights: Importance sampling weights
        """
        batch = []
        indices = []
        priorities = []
        
        # Divide priority range into batch_size segments
        segment = self.tree.total() / batch_size
        
        # Current beta for importance sampling
        beta = self._get_beta()
        
        # Sample one experience from each segment
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)
            
            idx, priority, data = self.tree.get(s)
            
            batch.append(data)
            indices.append(idx)
            priorities.append(priority)
        
        # Convert to numpy arrays
        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        dones = np.array([exp[4] for exp in batch])
        
        # Calculate importance sampling weights
        # w_i = (N * P(i))^(-beta) / max(w)
        total = self.tree.total()
        priorities = np.array(priorities)
        
        # Sampling probabilities
        probs = priorities / total
        
        # Importance sampling weights
        weights = np.power(self.tree.n_entries * probs, -beta)
        weights = weights / weights.max()  # Normalize by max weight
        
        self.frame_count += 1
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def _recompute_max_priority(self):
        """Insertion priority = current maximum leaf priority in the tree.

        Leaves live at tree[capacity-1 : 2*capacity-1]; untouched leaves
        are 0, so the max is exact. Falls back to 1.0 on an empty tree.
        """
        leaves = self.tree.tree[self.capacity - 1:]
        current_max = float(leaves.max()) if leaves.size else 0.0
        self.max_priority = current_max if current_max > 0 else 1.0
        self._updates_since_max_recompute = 0

    def update_priorities(self, indices, td_errors):
        """Update priorities based on TD errors."""
        td_errors = np.abs(td_errors)
        for idx, error in zip(indices, td_errors):
            priority = (error + self.EPSILON) ** self.ALPHA
            self.tree.update(idx, priority)
        self._updates_since_max_recompute += 1
        if self._updates_since_max_recompute >= self.MAX_RECOMPUTE_EVERY:
            self._recompute_max_priority()
    
    def __len__(self):
        """
        Returns:
            Current buffer size
        """
        return self.tree.n_entries







