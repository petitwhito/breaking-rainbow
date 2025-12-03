# Rainbow DQN for Atari Breakout

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)
![RL](https://img.shields.io/badge/Reinforcement%20Learning-DQN-purple)
![Atari](https://img.shields.io/badge/Atari-Breakout-orange)

Progressive implementation of Deep Q-Network improvements, from the original 2013 paper to Rainbow components. Each step builds upon the previous one, demonstrating the incremental gains from algorithmic enhancements.

## Deliverables

| Item | Location | Description |
|------|----------|-------------|
| Report | [`report.pdf`](report.pdf) | Full experimental report (LaTeX) |
| Source Code | [`train.py`](train.py), [`src/`](src/) | Training script and modules |
| Video | [`best_demo.mp4`](best_demo.mp4) | Best gameplay (C51, score: 383) |
| Experimental Results | [`papers/`](papers/) | Logs, checkpoints, videos per step |

## Results

| Step | Algorithm | Components | Best Score |
|------|-----------|------------|------------|
| 0 | DQN | Target Network | 212 |
| 1 | Double DQN | + Decoupled evaluation | 267 |
| 2 | Dueling DQN | + Value/Advantage streams | 380 |
| 3 | PER | + Prioritized sampling | 324 |
| 4 | N-step | + Multi-step returns | Failed |
| 5 | C51 | + Distributional RL | **383** (max: 398) |

## References

| Step | Paper | Authors | Year |
|------|-------|---------|------|
| 0 | [Human-level control through deep RL](https://www.nature.com/articles/nature14236) | Mnih et al. | 2015 |
| 1 | [Deep RL with Double Q-learning](https://arxiv.org/abs/1509.06461) | van Hasselt et al. | 2016 |
| 2 | [Dueling Network Architectures](https://arxiv.org/abs/1511.06581) | Wang et al. | 2016 |
| 3 | [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952) | Schaul et al. | 2016 |
| 5 | [A Distributional Perspective on RL](https://arxiv.org/abs/1707.06887) | Bellemare et al. | 2017 |

## Project Structure

```
├── src/
│   ├── config.py          # Hyperparameters
│   ├── preprocessing.py   # Frame processing (84x84, grayscale, stack)
│   ├── network.py         # DQN / Dueling / C51 architectures
│   ├── agent.py           # Training logic
│   ├── replay_buffer.py   # Uniform sampling
│   ├── prioritized_replay_buffer.py
│   └── sumtree.py         # Data structure for PER
├── train.py               # Training script
├── evaluate.py            # Evaluation script
├── record_video.py        # Record agent gameplay
├── papers/                # Results for each step
│   ├── step0_dqn/
│   ├── step1_double_dqn/
│   ├── step2_dueling/
│   ├── step3_per/
│   ├── step4_nstep_failed/
│   └── step5_c51/
├── report.pdf             # Full report
└── best_demo.mp4          # Best gameplay video (C51, score: 383)
```

## Installation

```bash
# Using UV (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# Or using pip
pip install torch gymnasium[atari] ale-py tensorboard opencv-python
```

## Usage

### Training

```bash
# Train with current config (see src/config.py)
uv run python train.py

# Resume from checkpoint
uv run python train.py --resume checkpoints/checkpoint_5000000.pth
```

### Evaluation

```bash
uv run python evaluate.py --model-path checkpoints/final_model.pth
```

### Record Video

```bash
uv run python record_video.py --model-path checkpoints/final_model.pth --num-episodes 5
```

### Monitor Training

```bash
uv run tensorboard --logdir logs
```

## Configuration

Key hyperparameters in `src/config.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `TOTAL_FRAMES` | 10M | Training budget |
| `BATCH_SIZE` | 32 | Minibatch size |
| `GAMMA` | 0.99 | Discount factor |
| `LEARNING_RATE` | 6.25e-5 | Adam LR (Rainbow) |
| `TARGET_UPDATE` | 10,000 | Target network sync |
| `REPLAY_SIZE` | 1M | Buffer capacity |

Rainbow components (toggle in config):
- `USE_DOUBLE_DQN`: Decoupled action selection/evaluation
- `USE_DUELING`: Value/Advantage stream separation
- `USE_PER`: Priority-based sampling (α=0.5, β=0.4→1.0)
- `USE_C51`: Distributional RL (51 atoms, V∈[-10,10])

## Hardware

Tested on:
- GPU: NVIDIA RTX 5070 Ti
- CPU: Intel Core Ultra 9
- Training time: ~12.5 hours for 10M frames (C51 configuration)

## License

MIT License - see [LICENSE](LICENSE)

## Acknowledgments

Based on the original DQN paper by DeepMind and subsequent improvements leading to Rainbow DQN.
