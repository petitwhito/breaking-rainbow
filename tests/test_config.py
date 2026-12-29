"""Regression tests for src/config.py (unittest, stdlib only).

Before the fix, DQNConfig accepted any value silently: NUM_ATOMS=1 later
divided by zero in DQNAgent's delta_z, V_MIN > V_MAX produced a descending
C51 support with clamp(min > max), GAMMA=1.5 / LEARNING_RATE<0 diverged
silently, LOG_INTERVAL=0 / EPSILON_DECAY_FRAMES=0 divided by zero in the
training loop, TRAINING_START >= TOTAL_FRAMES meant training never started,
and constructor overrides were impossible (TypeError) so a typo'd attribute
assignment silently created an unused attribute.
"""

import math
import unittest

from src.config import DQNConfig


class TestDefaultsUnchanged(unittest.TestCase):
    def test_default_values(self):
        config = DQNConfig()
        self.assertEqual(config.ENV_NAME, "ALE/Breakout-v5")
        self.assertEqual(config.FRAME_WIDTH, 84)
        self.assertEqual(config.NUM_ATOMS, 51)
        self.assertEqual((config.V_MIN, config.V_MAX), (-10, 10))
        self.assertEqual(config.GAMMA, 0.99)
        self.assertEqual(config.BATCH_SIZE, 32)
        self.assertEqual(config.TOTAL_FRAMES, 10_000_000)
        self.assertIs(config.USE_PER, True)
        self.assertIs(config.USE_NOISY_NETS, False)
        self.assertEqual(config.DEVICE, "cuda")

    def test_validate_returns_self(self):
        config = DQNConfig()
        self.assertIs(config.validate(), config)

    def test_instances_are_independent(self):
        first, second = DQNConfig(), DQNConfig()
        first.GAMMA = 0.9
        self.assertEqual(second.GAMMA, 0.99)
        self.assertEqual(DQNConfig.GAMMA, 0.99)


class TestConstructorOverrides(unittest.TestCase):
    def test_valid_overrides_applied(self):
        config = DQNConfig(GAMMA=0.9, USE_PER=False, BATCH_SIZE=64,
                           V_MIN=-5, V_MAX=5)
        self.assertEqual(config.GAMMA, 0.9)
        self.assertIs(config.USE_PER, False)
        self.assertEqual(config.BATCH_SIZE, 64)
        self.assertEqual((config.V_MIN, config.V_MAX), (-5, 5))

    def test_unknown_override_rejected_as_typo(self):
        with self.assertRaisesRegex(TypeError, "GAMAA"):
            DQNConfig(GAMAA=0.9)

    def test_all_problems_reported_at_once(self):
        with self.assertRaises(ValueError) as ctx:
            DQNConfig(GAMMA=1.5, NUM_ATOMS=1, LOG_INTERVAL=0)
        message = str(ctx.exception)
        for name in ("GAMMA", "NUM_ATOMS", "LOG_INTERVAL"):
            self.assertIn(name, message)


class TestInvalidValuesRejected(unittest.TestCase):
    def test_silently_corrupting_values(self):
        bad = [
            ("NUM_ATOMS", 1), ("GAMMA", 1.5), ("GAMMA", math.nan),
            ("GAMMA", math.inf), ("LEARNING_RATE", -1e-3),
            ("LEARNING_RATE", 0.0), ("EPSILON_END", 2.0),
            ("BATCH_SIZE", 0), ("PER_ALPHA", 2.0), ("PER_BETA_START", -0.1),
            ("LOG_INTERVAL", 0), ("EPSILON_DECAY_FRAMES", 0),
            ("FRAME_WIDTH", 0), ("GRAD_CLIP", 0.0), ("ADAM_EPSILON", 0.0),
            ("N_STEP", 0), ("REPLAY_MEMORY_SIZE", 0),
        ]
        for name, value in bad:
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    DQNConfig(**{name: value})

    def test_wrong_types_rejected(self):
        bad = [
            ("BATCH_SIZE", 32.0), ("BATCH_SIZE", True), ("GAMMA", "0.99"),
            ("USE_PER", "yes"), ("USE_PER", 1), ("ENV_NAME", ""),
            ("DEVICE", None),
        ]
        for name, value in bad:
            with self.subTest(name=name, value=value):
                with self.assertRaises(TypeError):
                    DQNConfig(**{name: value})

    def test_cross_field_rules(self):
        bad = [
            {"V_MIN": 10, "V_MAX": -10},
            {"V_MIN": 5, "V_MAX": 5},
            {"EPSILON_START": 0.1, "EPSILON_END": 0.5},
            {"TRAINING_START": 10_000_000},  # == TOTAL_FRAMES: never trains
            {"BATCH_SIZE": 2_000_000},       # > REPLAY_MEMORY_SIZE
        ]
        for overrides in bad:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    DQNConfig(**overrides)

    def test_boundary_values_accepted(self):
        config = DQNConfig(GAMMA=1.0, EPSILON_START=1.0, EPSILON_END=0.0,
                           PER_ALPHA=0.0, PER_BETA_START=1.0, NUM_ATOMS=2,
                           TRAINING_START=0, NO_OP_MAX=0)
        self.assertEqual(config.NUM_ATOMS, 2)


class TestAssignmentChecks(unittest.TestCase):
    def test_valid_assignment_still_works(self):
        config = DQNConfig()
        config.GAMMA = 0.95
        config.USE_C51 = False
        self.assertEqual(config.GAMMA, 0.95)
        self.assertIs(config.USE_C51, False)

    def test_invalid_assignment_rejected_and_value_kept(self):
        config = DQNConfig()
        with self.assertRaises(ValueError):
            config.GAMMA = 1.5
        self.assertEqual(config.GAMMA, 0.99)
        with self.assertRaises(TypeError):
            config.BATCH_SIZE = "32"
        self.assertEqual(config.BATCH_SIZE, 32)

    def test_cross_field_checked_by_validate_after_assignment(self):
        config = DQNConfig()
        config.V_MIN = 20  # per-field valid, cross-field invalid
        with self.assertRaisesRegex(ValueError, "V_MIN must be < V_MAX"):
            config.validate()

    def test_edited_class_default_caught_at_construction(self):
        # The historical workflow is editing the constants in config.py;
        # a bad edited default must fail at DQNConfig(), not mid-run.
        original = DQNConfig.NUM_ATOMS
        try:
            DQNConfig.NUM_ATOMS = 1
            with self.assertRaisesRegex(ValueError, "NUM_ATOMS"):
                DQNConfig()
        finally:
            DQNConfig.NUM_ATOMS = original


if __name__ == "__main__":
    unittest.main()
