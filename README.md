# PyTorch DQN Implementation (Atari)

A clean, PyTorch-native implementation of a Deep Q-Network (DQN) capable of learning Atari 2600 games directly from raw pixels.
I implemented this during my 2018-2019 AI Residency at Microsoft Research in order to learn the basics of reinforcement learning.

## Project Overview

This project implements the architecture described in the original DeepMind paper, *Playing Atari with Deep Reinforcement Learning*. It features:
* **Experience Replay**: To break correlations in observation sequences.
* **Target Network**: To stabilise training targets.
* **Frame Stacking & Skipping**: To capture temporal information from static frames.
* **TensorBoard Integration**: For real-time metric tracking.

## Installation

```bash
pip install torch gym[atari] torchvision tensorboard numpy
