"""
Frame preprocessing for DQN
Based on Mnih et al., 2015 (Nature) - Exact preprocessing from paper
"""

import numpy as np
import cv2
from collections import deque
from numbers import Integral


def _validate_positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


class FramePreprocessor:
    """
    Preprocesses Atari frames as described in Nature 2015 paper (Methods section):
    1. Take maximum value for each pixel over current frame and previous frame
       (removes flickering - objects appearing only in even/odd frames)
    2. Extract Y channel (luminance) from RGB frame
    3. Rescale to 84x84
    """
    
    def __init__(self, width=84, height=84):
        self.width = _validate_positive_int("width", width)
        self.height = _validate_positive_int("height", height)
        self.previous_frame = None  # Store previous frame for max operation
    
    def process(self, frame):
        """
        Preprocess a single frame according to Nature 2015 paper.
        
        Args:
            frame: RGB uint8 frame (210, 160, 3)

        Returns:
            Preprocessed frame (height, width); (84, 84) by default
        """
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or 0 in frame.shape[:2]:
            raise ValueError(
                f"frame must have shape (H, W, 3) with H, W > 0, got {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"frame must have dtype uint8, got {frame.dtype}")
        if self.previous_frame is not None and frame.shape != self.previous_frame.shape:
            raise ValueError(
                f"frame shape changed from {self.previous_frame.shape} to "
                f"{frame.shape}; call reset() before processing a new stream"
            )

        # Step 1: Take maximum over current and previous frame (Nature 2015)
        if self.previous_frame is not None:
            # Take max pixel-wise between current and previous frame
            max_frame = np.maximum(frame, self.previous_frame)
        else:
            # First frame: use current frame only
            max_frame = frame
        
        # Store current frame for next iteration
        self.previous_frame = frame.copy()
        
        # Step 2: Extract Y channel (luminance) from RGB
        # Convert RGB to YUV and extract Y channel
        yuv = cv2.cvtColor(max_frame, cv2.COLOR_RGB2YUV)
        y_channel = yuv[:, :, 0]  # Y channel (luminance)
        
        # Step 3: Rescale to width x height (Nature 2015: "rescale it to 84x84").
        # cv2.resize takes dsize as (width, height); the returned array is
        # therefore shaped (height, width).
        resized = cv2.resize(
            y_channel, (self.width, self.height), interpolation=cv2.INTER_AREA
        )
        
        return resized.astype(np.uint8)
    
    def reset(self):
        """Reset the preprocessor (clear previous frame)."""
        self.previous_frame = None


class FrameStack:
    """
    Stacks the last k frames to form the state representation.
    The DQN paper uses k=4 frames.
    """
    
    def __init__(self, num_frames=4):
        self.num_frames = _validate_positive_int("num_frames", num_frames)
        self.frames = deque(maxlen=num_frames)
    
    def reset(self):
        """Clear the frame buffer."""
        self.frames.clear()
    
    def push(self, frame):
        """
        Add a new frame to the stack.
        
        Args:
            frame: Preprocessed frame (height, width)
        """
        self.frames.append(frame)
    
    def get_state(self):
        """
        Get the current state (stacked frames).
        
        Returns:
            Stacked frames (num_frames, height, width), or None if not enough frames
        """
        if len(self.frames) < self.num_frames:
            return None
        return np.stack(self.frames, axis=0)
    
    def is_full(self):
        """Check if the frame buffer is full."""
        return len(self.frames) == self.num_frames


class AtariPreprocessor:
    """
    Complete preprocessing pipeline for Atari environments.
    Combines frame preprocessing and stacking.
    """
    
    def __init__(self, width=84, height=84, num_frames=4):
        self.preprocessor = FramePreprocessor(width, height)
        self.frame_stack = FrameStack(num_frames)
    
    def reset(self, frame):
        """
        Reset the preprocessor with an initial frame.
        Fills the frame stack by repeating the initial frame.
        
        Args:
            frame: Initial RGB frame
        
        Returns:
            Initial state (num_frames, height, width)
        """
        # Reset frame preprocessor (clears previous_frame)
        self.preprocessor.reset()
        
        processed = self.preprocessor.process(frame)
        self.frame_stack.reset()
        
        # Fill the stack with the initial frame (as per common practice)
        for _ in range(self.frame_stack.num_frames):
            self.frame_stack.push(processed)
        
        return self.frame_stack.get_state()
    
    def step(self, frame):
        """
        Process a new frame and update the state.
        
        Args:
            frame: New RGB frame
        
        Returns:
            Updated state (num_frames, height, width)
        """
        processed = self.preprocessor.process(frame)
        self.frame_stack.push(processed)
        return self.frame_stack.get_state()

