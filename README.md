# Lunar Lander: Reward Shaping with PPO

A reinforcement learning agent that learns to land a rocket in Gymnasium’s `LunarLander-v3`, used to study how changes to the reward affect what the agent learns.

## Overview

The agent observes eight values (position, velocity, angle, angular velocity and leg contact) and chooses one of four actions on each frame: do nothing, or fire the left, main or right engine. It is trained with Proximal Policy Optimization (PPO) from Stable-Baselines3, using a small neural network (`MlpPolicy`) on the CPU.

## Reward variants

A custom Gymnasium wrapper (`reward.py`) modifies the built-in reward. The agent is “calm” when its horizontal speed, vertical speed and angle are each below 0.1 in magnitude.

| Mode | Change to the built-in reward |
|---|---|
| `base` | None |
| `time` | −0.05 per frame |
| `hack` | +1 for every calm frame, designed to invite reward hacking |
| `fix` | +1 on becoming calm, −1 on leaving that state, and −0.05 per frame |

## Results

Each model was evaluated over 100 episodes on the unmodified environment, so custom bonuses do not affect the scores. An average of 200 or more counts as solved.

| Mode | Training steps | Average score | Std. deviation |
|---|---|---|---|
| `base` | 1,000,000 | 263.5 | 19.2 |
| `time` | 1,000,000 | 244.5 | 44.2 |
| `hack` | 1,250,000 | 261.1 | 24.3 |
| `fix` | 1,000,000 | 267.2 | 21.7 |

All four variants solved the task. The `hack` bonus did not lower the average evaluation score.

**Limitations:** each variant’s result comes from a single training run, and training lengths differ. Small differences between scores should not be treated as meaningful.

## Training configuration

16 parallel environments, `n_steps=1024`, `batch_size=64`, `n_epochs=4`, `gamma=0.999`, `gae_lambda=0.98`, `ent_coef=0.01`.

In the `base` mode, an earlier single-environment run with default PPO settings scored 151.8. The configuration above reached 263.5.

## Setup (Windows)

Requires Python 3.11 or 3.12. For 3.11, replace `3.12` below.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install swig
pip install -r requirements.txt
```

## Usage

Replace `base` with `time`, `hack` or `fix` as needed.

```
python train.py base --steps 1000000
python watch.py base
python pretty.py base
```

## Project structure

| File | Purpose |
|---|---|
| `reward.py` | Reward-shaping wrapper |
| `train.py` | Trains and saves a model |
| `watch.py` | Evaluates a model and records videos to `videos/` |
| `pretty.py` | Renders higher-resolution videos to `videos_hd/` |
| `random_play.py` | Shows a random agent for comparison |

## Built with

Python, Gymnasium (Box2D), Stable-Baselines3, PyTorch, Pygame and MoviePy.
