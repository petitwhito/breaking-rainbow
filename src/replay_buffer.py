"""
Experience Replay Buffer
Based on Mnih et al., 2013 (arXiv:1312.5602)
"""

import math
import random
from collections import deque

import numpy as np


def _validate_positive_int(name, value):
    """Return ``value`` as an int, rejecting bools, non-ints and values < 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_state(name, state, expected_shape):
    """Return a private uint8 copy of ``state``.

    Anything that is not already a uint8 array is rejected instead of being
    silently wrapped/truncated by ``np.array(..., dtype=np.uint8)`` at sample
    time (e.g. 300.7 -> 44, -1.2 -> 255). The copy also isolates the stored
    transition from later in-place mutation of the caller's array.
    """
    array = np.asarray(state)
    if array.dtype != np.uint8:
        raise TypeError(
            f"{name} must be a uint8 array (as produced by the preprocessor), "
            f"got dtype {array.dtype}"
        )
    if array.ndim == 0 or 0 in array.shape:
        raise ValueError(f"{name} must be a non-empty array, got shape {array.shape}")
    if expected_shape is not None and array.shape != expected_shape:
        raise ValueError(
            f"{name} has shape {array.shape}, expected {expected_shape} "
            "(shape of the first stored transition)"
        )
    return np.array(array, dtype=np.uint8, copy=True)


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
        self.capacity = _validate_positive_int("capacity", capacity)
        self.buffer = deque(maxlen=self.capacity)
        self._state_shape = None

    def push(self, state, action, reward, next_state, done):
        """
        Add a transition to the replay buffer.

        Args:
            state: Current state (4, 84, 84), uint8
            action: Action taken (non-negative int)
            reward: Reward received (finite float)
            next_state: Next state (4, 84, 84), uint8, same shape as state
            done: Whether episode ended (bool, or 0/1)

        Invalid transitions raise immediately instead of being stored and
        silently corrupting a later minibatch.
        """
        state = _validate_state("state", state, self._state_shape)
        next_state = _validate_state("next_state", next_state, state.shape)

        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError(f"action must be a non-negative int, got {type(action).__name__}")
        action = int(action)
        if action < 0:
            raise ValueError(f"action must be >= 0, got {action}")

        if isinstance(reward, bool) or not isinstance(
            reward, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"reward must be a finite number, got {type(reward).__name__}")
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward}")

        if isinstance(done, (bool, np.bool_)):
            done = bool(done)
        elif isinstance(done, (int, np.integer)) and int(done) in (0, 1):
            done = bool(done)
        else:
            raise TypeError(f"done must be a bool (or 0/1), got {done!r}")

        if self._state_shape is None:
            self._state_shape = state.shape
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Sample a random minibatch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Tuple of batched (states, actions, rewards, next_states, dones)
        """
        batch_size = _validate_positive_int("batch_size", batch_size)
        if batch_size > len(self.buffer):
            raise ValueError(
                f"batch_size={batch_size} exceeds the {len(self.buffer)} "
                "transition(s) currently stored; check is_ready() first"
            )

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
        batch_size = _validate_positive_int("batch_size", batch_size)
        return len(self.buffer) >= batch_size
