#!/usr/bin/env python3
"""
Feed-forward Multilayer Perceptron (MLP) policy for BlueROV2 autonomous control.

Default topology: 80 inputs (3x24 spherical proximity grid + 8 nav features)
-> 32 hidden units (tanh) -> 4 outputs (tanh: surge, sway, heave, yaw).
Total parameters: 80*32 + 32 + 32*4 + 4 = 2,724.
"""

import os
from typing import Tuple, Union
import numpy as np


def load_policy_weights(
    model_path: str,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, str]]:
    """
    Loads flat neural network weights from either a raw .npy array or an ES checkpoint dict.
    When `return_info=True`, returns `(weights, info_str)`.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    raw = np.load(model_path, allow_pickle=True)
    if raw.ndim == 0 and isinstance(raw.item(), dict) and 'best_theta' in raw.item():
        data = raw.item()
        weights = np.asarray(data['best_theta'], dtype=np.float64)
        info = f"Checkpoint (Gen {data.get('generation', 'N/A')}, BestFitness={data.get('best_fitness', 'N/A')})"
    else:
        weights = np.asarray(raw, dtype=np.float64)
        info = "Raw weights (.npy)"
    return (weights, info) if return_info else weights


class NeuralNetwork:
    """Single-hidden-layer MLP with flat genome packing for Evolution Strategies."""

    def __init__(self, input_size: int = 80, hidden_size: int = 32, output_size: int = 4):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.w1_size = self.input_size * self.hidden_size
        self.b1_size = self.hidden_size
        self.w2_size = self.hidden_size * self.output_size
        self.b2_size = self.output_size
        self.total_params = self.w1_size + self.b1_size + self.w2_size + self.b2_size

        self.W1 = np.zeros((self.input_size, self.hidden_size), dtype=np.float64)
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)
        self.W2 = np.zeros((self.hidden_size, self.output_size), dtype=np.float64)
        self.b2 = np.zeros(self.output_size, dtype=np.float64)

        self.init_xavier()

    @property
    def param_count(self) -> int:
        return self.total_params

    def init_xavier(self):
        """Xavier/Glorot uniform initialization for weights, zeros for biases."""
        limit1 = np.sqrt(6.0 / (self.input_size + self.hidden_size))
        self.W1 = np.random.uniform(-limit1, limit1, (self.input_size, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)

        limit2 = np.sqrt(6.0 / (self.hidden_size + self.output_size))
        self.W2 = np.random.uniform(-limit2, limit2, (self.hidden_size, self.output_size))
        self.b2 = np.zeros(self.output_size, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Runs forward inference: y = tanh(tanh(x @ W1 + b1) @ W2 + b2) in [-1, 1]^4."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input size mismatch: expected {self.input_size}, got {x.shape[0]}")

        hidden = np.tanh(np.dot(x, self.W1) + self.b1)
        return np.tanh(np.dot(hidden, self.W2) + self.b2)

    def get_weights_flat(self) -> np.ndarray:
        """Flattens [W1, b1, W2, b2] into a single 1D genome vector."""
        return np.concatenate([self.W1.flatten(), self.b1, self.W2.flatten(), self.b2])

    def set_weights_flat(self, flat_weights: np.ndarray):
        """Restores layer matrices from a 1D genome vector."""
        flat_weights = np.asarray(flat_weights, dtype=np.float64)
        if flat_weights.shape[0] != self.total_params:
            raise ValueError(
                f"Weight vector size mismatch: expected {self.total_params}, got {flat_weights.shape[0]}"
            )

        idx1 = self.w1_size
        idx2 = idx1 + self.b1_size
        idx3 = idx2 + self.w2_size

        self.W1 = flat_weights[:idx1].reshape((self.input_size, self.hidden_size))
        self.b1 = flat_weights[idx1:idx2]
        self.W2 = flat_weights[idx2:idx3].reshape((self.hidden_size, self.output_size))
        self.b2 = flat_weights[idx3:]

    def save(self, filepath: str):
        """Saves flat weights to a .npy file."""
        np.save(filepath, self.get_weights_flat())

    def load(self, filepath: str):
        """Loads flat weights from a .npy file."""
        self.set_weights_flat(np.load(filepath))
