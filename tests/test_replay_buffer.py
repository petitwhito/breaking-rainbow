"""Regression tests for src/replay_buffer.py (unittest, numpy only).

Before the fix, invalid transitions were stored as-is and silently
corrupted at sample time: float/out-of-range states wrapped to uint8
(300.7 -> 44, -1.2 -> 255), NaN rewards and done=2 passed through,
capacity=0 silently dropped every transition, sample(0) raised a cryptic
unpacking error and is_ready(0) was True on an empty buffer.
"""

import random
import unittest

import numpy as np

from src.replay_buffer import ReplayBuffer


def state(value=0, shape=(4, 84, 84)):
    return np.full(shape, value, dtype=np.uint8)


class TestValidBehaviourUnchanged(unittest.TestCase):
    def test_push_sample_roundtrip(self):
        random.seed(0)
        buf = ReplayBuffer(capacity=10)
        for i in range(5):
            buf.push(state(i), i % 4, float(i), state(i + 1), i == 4)
        self.assertEqual(len(buf), 5)
        self.assertTrue(buf.is_ready(5))
        self.assertFalse(buf.is_ready(6))
        states, actions, rewards, next_states, dones = buf.sample(5)
        self.assertEqual(states.shape, (5, 4, 84, 84))
        self.assertEqual(states.dtype, np.uint8)
        self.assertEqual(actions.dtype, np.int64)
        self.assertEqual(rewards.dtype, np.float32)
        self.assertEqual(next_states.shape, (5, 4, 84, 84))
        self.assertEqual(sorted(rewards.tolist()), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(sorted(dones.tolist()), [0.0, 0.0, 0.0, 0.0, 1.0])

    def test_capacity_evicts_oldest(self):
        buf = ReplayBuffer(capacity=3)
        for i in range(5):
            buf.push(state(i), 0, float(i), state(i), False)
        self.assertEqual(len(buf), 3)
        _, _, rewards, _, _ = buf.sample(3)
        self.assertEqual(sorted(rewards.tolist()), [2.0, 3.0, 4.0])

    def test_done_accepts_zero_one(self):
        buf = ReplayBuffer(capacity=2)
        buf.push(state(), 0, 0.0, state(), 1)
        _, _, _, _, dones = buf.sample(1)
        self.assertEqual(dones.tolist(), [1.0])

    def test_stored_state_isolated_from_caller_mutation(self):
        buf = ReplayBuffer(capacity=2)
        s = state(7)
        buf.push(s, 0, 0.0, state(7), False)
        s[:] = 99
        states, _, _, _, _ = buf.sample(1)
        self.assertTrue((states == 7).all())


class TestInvalidInputRejected(unittest.TestCase):
    def test_capacity_must_be_positive_int(self):
        for bad in (0, -1, True, 1.5, "10"):
            with self.subTest(capacity=bad):
                with self.assertRaises((TypeError, ValueError)):
                    ReplayBuffer(capacity=bad)

    def test_non_uint8_state_rejected_not_wrapped(self):
        buf = ReplayBuffer(capacity=10)
        bad_states = [
            np.array([[300.7, -1.2], [1.9, 255.9]]),  # float, out of range
            np.zeros((4, 84, 84), dtype=np.float32),  # normalised floats
            np.zeros((4, 84, 84), dtype=np.int64),
            np.zeros((4, 84, 84), dtype=bool),
        ]
        for bad in bad_states:
            with self.subTest(dtype=bad.dtype):
                with self.assertRaises(TypeError):
                    buf.push(bad, 0, 0.0, state(), False)
                with self.assertRaises(TypeError):
                    buf.push(state(), 0, 0.0, bad, False)
        self.assertEqual(len(buf), 0)

    def test_state_shape_must_be_consistent(self):
        buf = ReplayBuffer(capacity=10)
        buf.push(state(shape=(2, 2)), 0, 0.0, state(shape=(2, 2)), False)
        with self.assertRaises(ValueError):
            buf.push(state(shape=(3, 3)), 0, 0.0, state(shape=(3, 3)), False)
        with self.assertRaises(ValueError):
            buf.push(state(shape=(2, 2)), 0, 0.0, state(shape=(3, 3)), False)
        self.assertEqual(len(buf), 1)

    def test_action_reward_done_validated(self):
        buf = ReplayBuffer(capacity=10)
        cases = [
            (-1, 0.0, False),  # negative action
            (1.5, 0.0, False),  # float action
            (True, 0.0, False),  # bool action
            (0, float("nan"), False),
            (0, float("inf"), False),
            (0, "1", False),
            (0, 0.0, 2),  # done outside {0, 1}
            (0, 0.0, "yes"),
        ]
        for action, reward, done in cases:
            with self.subTest(action=action, reward=reward, done=done):
                with self.assertRaises((TypeError, ValueError)):
                    buf.push(state(), action, reward, state(), done)
        self.assertEqual(len(buf), 0)

    def test_sample_batch_size_validated(self):
        buf = ReplayBuffer(capacity=10)
        buf.push(state(), 0, 0.0, state(), False)
        for bad in (0, -1, 2, True, 1.5):
            with self.subTest(batch_size=bad):
                with self.assertRaises((TypeError, ValueError)):
                    buf.sample(bad)

    def test_is_ready_batch_size_validated(self):
        buf = ReplayBuffer(capacity=10)
        for bad in (0, -5, True):
            with self.subTest(batch_size=bad):
                with self.assertRaises((TypeError, ValueError)):
                    buf.is_ready(bad)
        self.assertFalse(buf.is_ready(1))


if __name__ == "__main__":
    unittest.main()
