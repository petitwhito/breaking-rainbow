"""Tests for src/preprocessing.py (run with pytest or unittest)."""

import sys
import types
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    # Minimal stand-in honoring the cv2 contract used by preprocessing
    # (dsize=(width, height), Y channel first) so the size/validation
    # logic is testable without OpenCV installed. Pixel values are
    # nearest-neighbour, not INTER_AREA; shape behavior is identical.
    fake = types.ModuleType("cv2")
    fake.COLOR_RGB2YUV = 0
    fake.INTER_AREA = 0
    fake.cvtColor = lambda frame, code: frame.copy()

    def _resize(img, dsize, interpolation=None):
        width, height = dsize
        rows = np.linspace(0, img.shape[0] - 1, height).astype(int)
        cols = np.linspace(0, img.shape[1] - 1, width).astype(int)
        return img[np.ix_(rows, cols)]

    fake.resize = _resize
    sys.modules["cv2"] = fake

from src.preprocessing import AtariPreprocessor, FramePreprocessor, FrameStack


def rgb_frame(value=0, shape=(210, 160, 3)):
    return np.full(shape, value, dtype=np.uint8)


class TestFramePreprocessorSize(unittest.TestCase):
    def test_default_size_is_84x84(self):
        out = FramePreprocessor().process(rgb_frame())
        self.assertEqual(out.shape, (84, 84))
        self.assertEqual(out.dtype, np.uint8)

    def test_custom_size_is_honored(self):
        # Regression: width/height used to be stored but ignored; process()
        # always resized to (84, 84). cv2 dsize is (width, height), so the
        # array shape is (height, width) = (21, 42) here.
        out = FramePreprocessor(width=42, height=21).process(rgb_frame())
        self.assertEqual(out.shape, (21, 42))

    def test_atari_preprocessor_custom_size_and_stack(self):
        pre = AtariPreprocessor(width=42, height=21, num_frames=2)
        self.assertEqual(pre.reset(rgb_frame()).shape, (2, 21, 42))
        self.assertEqual(pre.step(rgb_frame()).shape, (2, 21, 42))

    def test_invalid_sizes_raise(self):
        for kwargs in ({"width": 0}, {"width": -1}, {"height": 0},
                       {"width": 84.5}, {"width": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FramePreprocessor(**kwargs)
        for bad in (0, -1, 2.5, True):
            with self.subTest(num_frames=bad):
                with self.assertRaises(ValueError):
                    FrameStack(bad)


class TestFrameValidation(unittest.TestCase):
    def test_invalid_frames_raise(self):
        bad_frames = [
            np.zeros((210, 160), dtype=np.uint8),        # grayscale
            np.zeros((210, 160, 4), dtype=np.uint8),     # 4 channels
            np.zeros((0, 160, 3), dtype=np.uint8),       # empty
            np.zeros((210, 160, 3), dtype=np.float32),   # not uint8
        ]
        for frame in bad_frames:
            with self.subTest(shape=frame.shape, dtype=frame.dtype):
                with self.assertRaises(ValueError):
                    # Fresh instance: a reused one could raise for an
                    # unrelated shape mismatch against the previous frame.
                    FramePreprocessor().process(frame)

    def test_shape_change_raises_instead_of_broadcasting(self):
        # (210, 1, 3) would silently broadcast against the previous
        # (210, 160, 3) frame in np.maximum without this check.
        pre = FramePreprocessor()
        pre.process(rgb_frame())
        with self.assertRaises(ValueError):
            pre.process(rgb_frame(shape=(210, 1, 3)))
        # After reset(), a new stream shape is accepted again.
        pre.reset()
        self.assertEqual(pre.process(rgb_frame(shape=(100, 80, 3))).shape, (84, 84))


class TestPreprocessingBehaviour(unittest.TestCase):
    def test_max_over_previous_frame_keeps_flickering_pixel(self):
        pre = FramePreprocessor()
        pre.process(rgb_frame(255))
        # Current frame is black, but max(current, previous) is white.
        self.assertGreater(int(pre.process(rgb_frame(0)).mean()), 200)
        # Previous frame is now black, so the output is black again.
        self.assertLess(int(pre.process(rgb_frame(0)).mean()), 5)

    def test_reset_fills_stack_and_step_shifts_it(self):
        pre = AtariPreprocessor(num_frames=4)
        state = pre.reset(rgb_frame(0))
        self.assertEqual(state.shape, (4, 84, 84))
        state = pre.step(rgb_frame(255))
        self.assertLess(int(state[0].mean()), 5)       # oldest frame kept
        self.assertGreater(int(state[-1].mean()), 200)  # newest frame last


if __name__ == "__main__":
    unittest.main()
