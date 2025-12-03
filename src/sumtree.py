"""
SumTree data structure for Prioritized Experience Replay
Based on Schaul et al., 2015 (arXiv:1511.05952)
"""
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
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write_index = 0
        self.n_entries = 0
    
    def _propagate(self, idx, change):
        """
        Update parent nodes recursively up to root.
        
        Args:
            idx: Tree index to propagate from
            change: Delta value to add
        """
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
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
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
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        
        return idx, self.tree[idx], self.data[data_idx]









