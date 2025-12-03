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
