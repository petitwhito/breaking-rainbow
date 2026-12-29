"""
DQN Configuration - Rainbow Components
References:
    - Mnih et al. (2015) Nature: Target Network
    - van Hasselt et al. (2016): Double DQN
    - Wang et al. (2016): Dueling Architecture
    - Schaul et al. (2016): Prioritized Experience Replay
    - Bellemare et al. (2017): C51 Distributional RL
    - Hessel et al. (2017): Rainbow
"""

import math


class DQNConfig:
    # Environment
    ENV_NAME = "ALE/Breakout-v5"
    FRAME_SKIP = 4
    
    # Preprocessing (Nature 2015)
    FRAME_WIDTH = 84
    FRAME_HEIGHT = 84
    FRAME_STACK = 4
    
    # Network Architecture (Nature 2015)
    CONV1_FILTERS = 32
    CONV1_KERNEL = 8
    CONV1_STRIDE = 4
    CONV2_FILTERS = 64
    CONV2_KERNEL = 4
    CONV2_STRIDE = 2
    CONV3_FILTERS = 64
    CONV3_KERNEL = 3
    CONV3_STRIDE = 1
    FC_HIDDEN_SIZE = 512

    # Rainbow Components
    USE_DOUBLE_DQN = True
    USE_DUELING = True
    USE_PER = True
    USE_C51 = True
    USE_NOISY_NETS = False
    
    # C51 Parameters (Bellemare et al. 2017)
    NUM_ATOMS = 51
    V_MIN = -10
    V_MAX = 10
    
    # N-step Returns (disabled for stability)
    N_STEP = 1
    
    # Prioritized Experience Replay (Schaul et al. 2016)
    PER_ALPHA = 0.5
    PER_BETA_START = 0.4
    PER_BETA_FRAMES = 10_000_000
    PER_EPSILON = 1e-6
    
    # Noisy Nets
    NOISY_STD_INIT = 0.5
    
    # Exploration (C51 paper)
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY_FRAMES = 250_000
    
    # Training
    REPLAY_MEMORY_SIZE = 1_000_000
    BATCH_SIZE = 32
    GAMMA = 0.99
    
    # Optimizer (Rainbow: Adam with specific epsilon)
    LEARNING_RATE = 0.0000625
    ADAM_EPSILON = 1.5e-4
    
    # Gradient clipping
    GRAD_CLIP = 10.0
    
    # Training schedule
    TOTAL_FRAMES = 10_000_000
    TRAINING_START = 50_000
    UPDATE_FREQUENCY = 1
    TARGET_UPDATE_FREQUENCY = 10_000
    
    REWARD_CLIP = True
    NO_OP_MAX = 30
    
    # Evaluation
    EVAL_EPSILON = 0.001
    
    # Logging
    LOG_INTERVAL = 10_000
    SAVE_INTERVAL = 100_000
    EVAL_INTERVAL = 50_000
    EVAL_EPISODES = 10
    
    DEVICE = "cuda"

    # --- Validation -----------------------------------------------------
    # The defaults above are unchanged. What is new is that invalid values
    # fail fast at construction/assignment instead of exploding late or,
    # worse, silently corrupting a run: NUM_ATOMS=1 divides by zero in
    # DQNAgent's delta_z, V_MIN > V_MAX gives a descending C51 support and
    # clamp(min > max), GAMMA > 1 / LEARNING_RATE < 0 diverge silently,
    # *_INTERVAL=0 / EPSILON_DECAY_FRAMES=0 divide by zero in the training
    # loop, and TRAINING_START >= TOTAL_FRAMES means training never starts.
    # Overrides go through the constructor (unknown names are rejected, so
    # a typo cannot silently create an unused attribute); plain assignment
    # to a known field is checked per-field, cross-field rules are checked
    # by validate() (called by __init__).

    _INT_MINIMUMS = {
        "FRAME_SKIP": 1, "FRAME_WIDTH": 1, "FRAME_HEIGHT": 1,
        "FRAME_STACK": 1, "CONV1_FILTERS": 1, "CONV1_KERNEL": 1,
        "CONV1_STRIDE": 1, "CONV2_FILTERS": 1, "CONV2_KERNEL": 1,
        "CONV2_STRIDE": 1, "CONV3_FILTERS": 1, "CONV3_KERNEL": 1,
        "CONV3_STRIDE": 1, "FC_HIDDEN_SIZE": 1, "NUM_ATOMS": 2,
        "N_STEP": 1, "PER_BETA_FRAMES": 1, "EPSILON_DECAY_FRAMES": 1,
        "REPLAY_MEMORY_SIZE": 1, "BATCH_SIZE": 1, "TOTAL_FRAMES": 1,
        "TRAINING_START": 0, "UPDATE_FREQUENCY": 1,
        "TARGET_UPDATE_FREQUENCY": 1, "NO_OP_MAX": 0, "LOG_INTERVAL": 1,
        "SAVE_INTERVAL": 1, "EVAL_INTERVAL": 1, "EVAL_EPISODES": 1,
    }
    # name -> (low, high, low_is_exclusive); high=None means unbounded
    _FLOAT_BOUNDS = {
        "V_MIN": (None, None, False), "V_MAX": (None, None, False),
        "PER_ALPHA": (0.0, 1.0, False), "PER_BETA_START": (0.0, 1.0, False),
        "PER_EPSILON": (0.0, None, False), "NOISY_STD_INIT": (0.0, None, False),
        "EPSILON_START": (0.0, 1.0, False), "EPSILON_END": (0.0, 1.0, False),
        "GAMMA": (0.0, 1.0, False), "LEARNING_RATE": (0.0, None, True),
        "ADAM_EPSILON": (0.0, None, True), "GRAD_CLIP": (0.0, None, True),
        "EVAL_EPSILON": (0.0, 1.0, False),
    }
    _BOOL_FIELDS = frozenset({
        "USE_DOUBLE_DQN", "USE_DUELING", "USE_PER", "USE_C51",
        "USE_NOISY_NETS", "REWARD_CLIP",
    })
    _STR_FIELDS = frozenset({"ENV_NAME", "DEVICE"})

    @classmethod
    def _known_fields(cls):
        return (set(cls._INT_MINIMUMS) | set(cls._FLOAT_BOUNDS)
                | cls._BOOL_FIELDS | cls._STR_FIELDS)

    @classmethod
    def _check_field(cls, name, value):
        """Raise TypeError/ValueError if one field value is invalid."""
        if name in cls._INT_MINIMUMS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {value!r}")
            if value < cls._INT_MINIMUMS[name]:
                raise ValueError(
                    f"{name} must be >= {cls._INT_MINIMUMS[name]}, got {value}")
        elif name in cls._FLOAT_BOUNDS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number, got {value!r}")
            low, high, low_exclusive = cls._FLOAT_BOUNDS[name]
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
            if low is not None and (value <= low if low_exclusive else value < low):
                op = ">" if low_exclusive else ">="
                raise ValueError(f"{name} must be {op} {low}, got {value}")
            if high is not None and value > high:
                raise ValueError(f"{name} must be <= {high}, got {value}")
        elif name in cls._BOOL_FIELDS:
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool, got {value!r}")
        elif name in cls._STR_FIELDS:
            if not isinstance(value, str) or not value:
                raise TypeError(f"{name} must be a non-empty str, got {value!r}")

    def __init__(self, **overrides):
        unknown = sorted(set(overrides) - self._known_fields())
        if unknown:
            raise TypeError(
                f"unknown DQNConfig field(s): {', '.join(unknown)} "
                "(typo? overrides must name an existing field)")
        for name, value in overrides.items():
            object.__setattr__(self, name, value)
        self.validate()

    def __setattr__(self, name, value):
        # Known fields are checked before mutating, so a rejected
        # assignment leaves the previous value in place. Unknown names
        # stay allowed for backwards compatibility; use constructor
        # overrides when typo protection matters.
        if name in self._known_fields():
            self._check_field(name, value)
        object.__setattr__(self, name, value)

    def validate(self):
        """Check every field plus cross-field rules; raise TypeError if
        any field has the wrong type, else ValueError, listing all
        problems found. Returns self for chaining."""
        errors = []
        bad = set()
        for name in sorted(self._known_fields()):
            try:
                self._check_field(name, getattr(self, name))
            except (TypeError, ValueError) as exc:
                errors.append(exc)
                bad.add(name)
        cross = [
            ("V_MIN", "V_MAX", lambda: self.V_MIN < self.V_MAX,
             f"V_MIN must be < V_MAX, got V_MIN={self.V_MIN}, V_MAX={self.V_MAX}"),
            ("EPSILON_END", "EPSILON_START",
             lambda: self.EPSILON_END <= self.EPSILON_START,
             f"EPSILON_END must be <= EPSILON_START, got "
             f"EPSILON_END={self.EPSILON_END}, EPSILON_START={self.EPSILON_START}"),
            ("TRAINING_START", "TOTAL_FRAMES",
             lambda: self.TRAINING_START < self.TOTAL_FRAMES,
             f"TRAINING_START must be < TOTAL_FRAMES, got "
             f"TRAINING_START={self.TRAINING_START}, TOTAL_FRAMES={self.TOTAL_FRAMES}"),
            ("BATCH_SIZE", "REPLAY_MEMORY_SIZE",
             lambda: self.BATCH_SIZE <= self.REPLAY_MEMORY_SIZE,
             f"BATCH_SIZE must be <= REPLAY_MEMORY_SIZE, got "
             f"BATCH_SIZE={self.BATCH_SIZE}, "
             f"REPLAY_MEMORY_SIZE={self.REPLAY_MEMORY_SIZE}"),
        ]
        for first, second, holds, message in cross:
            if first not in bad and second not in bad and not holds():
                errors.append(ValueError(message))
        if errors:
            exc_type = (TypeError if any(isinstance(e, TypeError) for e in errors)
                        else ValueError)
            raise exc_type("invalid DQNConfig: "
                           + "; ".join(str(e) for e in errors))
        return self
