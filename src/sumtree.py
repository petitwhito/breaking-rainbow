"""
SumTree data structure for Prioritized Experience Replay
Based on Schaul et al., 2015 (arXiv:1511.05952)
"""
import math

import numpy as np


class SumTree:
    """
    Binary tree data structure where parent node = sum of children.
    Allows efficient sampling based on priorities and O(log n) updates.
    """
    
    def __init__(self, capacity):
        """
        Args:
            capacity: Maximum number of leaf nodes (experiences)
        """
        if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)):
            raise TypeError("capacity must be an integer")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1)
        self.data = np.zeros(self.capacity, dtype=object)
        self.write_index = 0
        self.n_entries = 0
    
    def _propagate(self, idx, change):
        """
        Update parent nodes recursively up to root.
        
        Args:
            idx: Tree index to propagate from
            change: Delta value to add
        """
        if idx == 0:
            return
        parent = (idx - 1) // 2
        self.tree[parent] += change
        
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx, s):
        """
        Find leaf node that corresponds to sample value s.
        
        Args:
            idx: Current tree node index
            s: Sample value to find
            
        Returns:
            Leaf index corresponding to sample value
        """
        left = 2 * idx + 1
        right = left + 1
        
        # If leaf node, return it
        if left >= len(self.tree):
            return idx
        
        # Navigate tree based on cumulative sum
        if s < self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    @staticmethod
    def _validate_priority(priority):
        if isinstance(priority, bool) or not isinstance(
            priority, (int, float, np.integer, np.floating)
        ):
            raise TypeError("priority must be a real number")
        priority = float(priority)
        if not math.isfinite(priority) or priority < 0:
            raise ValueError("priority must be finite and >= 0")
        return priority

    def total(self):
        """
        Returns:
            Sum of all priorities (root node value)
        """
        return self.tree[0]
    
    def add(self, priority, data):
        """
        Add new experience with given priority.
        
        Args:
            priority: Priority value (TD error)
            data: Experience tuple (state, action, reward, next_state, done)
        """
        priority = self._validate_priority(priority)

        # Tree index for this write
        idx = self.write_index + self.capacity - 1
        
        # Store data
        self.data[self.write_index] = data
        
        # Update tree
        self.update(idx, priority)
        
        # Move write pointer
        self.write_index += 1
        if self.write_index >= self.capacity:
            self.write_index = 0
        
        # Track number of entries
        if self.n_entries < self.capacity:
            self.n_entries += 1
    
    def update(self, idx, priority):
        """
        Update priority of a leaf node.
        
        Args:
            idx: Tree index (not data index)
            priority: New priority value
        """
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError("idx must be an integer tree index")
        if not self.capacity - 1 <= idx <= 2 * self.capacity - 2:
            raise ValueError(
                f"idx must be a leaf index in "
                f"[{self.capacity - 1}, {2 * self.capacity - 2}], got {idx}"
            )
        priority = self._validate_priority(priority)
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
    
    def get(self, s):
        """
        Get leaf index, priority value, and data for sample value s.
        
        Args:
            s: Sample value (uniform random in [0, total()])
            
        Returns:
            tuple: (tree_idx, priority, data)
        """
        if isinstance(s, bool) or not isinstance(
            s, (int, float, np.integer, np.floating)
        ):
            raise TypeError("s must be a real number")
        total = self.total()
        if total <= 0:
            raise ValueError("cannot sample from an empty SumTree (total priority is 0)")
        if not math.isfinite(s) or s < 0 or s > total:
            raise ValueError(f"s must be in [0, total()={total}], got {s}")
        if s == total:
            s = float(np.nextafter(total, 0.0))
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        
        return idx, self.tree[idx], self.data[data_idx]









