"""Regression tests for src/sumtree.py (unittest, numpy only).

Before the fix: a NaN priority permanently poisoned total() (the delta
propagation could never repair it), capacity=1 recursed forever through
parent index -1, get() on an empty tree returned phantom data (0), a
zero-priority leaf was returned for s == 0, and update() accepted
internal/negative indices with the same infinite recursion.
"""

import math
import unittest

import numpy as np

from src.sumtree import SumTree


class TestValidBehaviourUnchanged(unittest.TestCase):
    def test_add_total_and_sampling_proportions(self):
        tree = SumTree(4)
        for priority, data in [(1.0, "a"), (2.0, "b"), (1.0, "c")]:
            tree.add(priority, data)
        self.assertEqual(tree.total(), 4.0)
        self.assertEqual(tree.n_entries, 3)
        # Segments [0,1) -> a, [1,3) -> b, [3,4] -> c (s == total included)
        self.assertEqual(tree.get(0.0)[2], "a")
        self.assertEqual(tree.get(0.999)[2], "a")
        self.assertEqual(tree.get(1.0)[2], "b")
        self.assertEqual(tree.get(2.999)[2], "b")
        self.assertEqual(tree.get(3.0)[2], "c")
        self.assertEqual(tree.get(4.0)[2], "c")

    def test_wrap_around_overwrites_oldest(self):
        tree = SumTree(2)
        tree.add(1.0, "old")
        tree.add(1.0, "b")
        tree.add(3.0, "new")  # overwrites "old"
        self.assertEqual(tree.total(), 4.0)
        self.assertEqual(tree.n_entries, 2)
        self.assertEqual(tree.get(0.5)[2], "new")
        self.assertEqual(tree.get(3.5)[2], "b")

    def test_update_leaf_priority(self):
        tree = SumTree(4)
        tree.add(1.0, "a")
        tree.add(1.0, "b")
        idx, priority, data = tree.get(0.5)
        self.assertEqual((priority, data), (1.0, "a"))
        tree.update(idx, 3.0)
        self.assertEqual(tree.total(), 4.0)
        self.assertEqual(tree.get(2.5)[2], "a")

    def test_non_power_of_two_capacity(self):
        tree = SumTree(5)
        for i in range(5):
            tree.add(1.0, i)
        self.assertEqual(tree.total(), 5.0)
        seen = {tree.get(s + 0.5)[2] for s in range(5)}
        self.assertEqual(seen, {0, 1, 2, 3, 4})


class TestCapacityOne(unittest.TestCase):
    def test_single_leaf_is_root(self):
        tree = SumTree(1)
        tree.add(2.0, "only")
        self.assertEqual(tree.total(), 2.0)
        self.assertEqual(tree.get(0.0), (0, 2.0, "only"))
        self.assertEqual(tree.get(2.0), (0, 2.0, "only"))
        tree.update(0, 5.0)
        self.assertEqual(tree.total(), 5.0)
        tree.add(1.0, "replaced")
        self.assertEqual(tree.total(), 1.0)
        self.assertEqual(tree.get(0.5)[2], "replaced")

    def test_invalid_capacity_rejected(self):
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                SumTree(bad)
        for bad in (2.5, True, "4", None):
            with self.assertRaises(TypeError):
                SumTree(bad)


class TestPriorityValidation(unittest.TestCase):
    def test_nan_priority_cannot_poison_tree(self):
        tree = SumTree(4)
        tree.add(1.0, "a")
        idx = tree.get(0.5)[0]
        with self.assertRaises(ValueError):
            tree.update(idx, math.nan)
        with self.assertRaises(ValueError):
            tree.add(math.nan, "b")
        # Tree untouched and still usable afterwards
        self.assertEqual(tree.total(), 1.0)
        self.assertEqual(tree.n_entries, 1)
        tree.update(idx, 2.0)
        self.assertEqual(tree.total(), 2.0)

    def test_negative_and_infinite_priorities_rejected(self):
        tree = SumTree(4)
        for bad in (-1.0, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                tree.add(bad, "x")
        self.assertEqual(tree.total(), 0.0)
        self.assertEqual(tree.n_entries, 0)

    def test_non_numeric_priority_rejected(self):
        tree = SumTree(4)
        for bad in ("1", None, True):
            with self.assertRaises(TypeError):
                tree.add(bad, "x")

    def test_numpy_scalar_priority_accepted(self):
        tree = SumTree(2)
        tree.add(np.float64(1.5), "a")
        self.assertEqual(tree.total(), 1.5)


class TestGetValidation(unittest.TestCase):
    def test_empty_tree_raises_instead_of_phantom_data(self):
        tree = SumTree(4)
        with self.assertRaises(ValueError):
            tree.get(0.0)

    def test_zero_priority_leaf_never_returned(self):
        tree = SumTree(4)
        tree.add(0.0, "zero")
        tree.add(1.0, "one")
        tree.add(1.0, "two")
        self.assertEqual(tree.get(0.0)[2], "one")
        self.assertEqual(tree.get(tree.total())[2], "two")

    def test_out_of_range_sample_rejected(self):
        tree = SumTree(2)
        tree.add(1.0, "a")
        for bad in (-0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                tree.get(bad)


class TestUpdateIndexValidation(unittest.TestCase):
    def test_internal_and_out_of_range_indices_rejected(self):
        tree = SumTree(4)  # leaves are indices 3..6
        tree.add(1.0, "a")
        for bad in (0, 1, 2, 7, -1):
            with self.assertRaises(ValueError):
                tree.update(bad, 1.0)
        self.assertEqual(tree.total(), 1.0)

    def test_non_integer_index_rejected(self):
        tree = SumTree(4)
        tree.add(1.0, "a")
        for bad in (3.0, "3", True, None):
            with self.assertRaises(TypeError):
                tree.update(bad, 1.0)


if __name__ == "__main__":
    unittest.main()
