#!/usr/bin/env python3
"""
Lightweight Multilayer Perceptron (MLP) for BlueROV2 autonomous control.
Architecture: 820 Inputs -> 64 Hidden (tanh) -> 4 Outputs (tanh).
Designed for fast vectorized inference and direct genome manipulation via Evolution Strategies.
"""

import numpy as np


class NeuralNetwork:
    """
    Feed-forward neural network with 1 hidden layer.
    Uses Xavier/Glorot uniform initialization to prevent pre-activation saturation.
    """

    def __init__(self, input_size: int = 820, hidden_size: int = 64, output_size: int = 4):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Parameter counts
        self.w1_size = self.input_size * self.hidden_size      # 820 * 64 = 52,480
        self.b1_size = self.hidden_size                        # 64
        self.w2_size = self.hidden_size * self.output_size     # 64 * 4 = 256
        self.b2_size = self.output_size                        # 4
        self.total_params = self.w1_size + self.b1_size + self.w2_size + self.b2_size  # 52,804

        # Weight matrices and bias vectors
        self.W1 = np.zeros((self.input_size, self.hidden_size), dtype=np.float64)
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)
        self.W2 = np.zeros((self.hidden_size, self.output_size), dtype=np.float64)
        self.b2 = np.zeros(self.output_size, dtype=np.float64)

        # Initialize with Xavier uniform distribution
        self.init_xavier()

    @property
    def param_count(self) -> int:
        return self.total_params

    def init_xavier(self):
        """
        Initializes weights using the Xavier/Glorot uniform distribution.
        W ~ U[-limit, limit], where limit = sqrt(6 / (fan_in + fan_out)).
        Biases are initialized to 0.0.
        """
        limit1 = np.sqrt(6.0 / (self.input_size + self.hidden_size))
        self.W1 = np.random.uniform(-limit1, limit1, (self.input_size, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)

        limit2 = np.sqrt(6.0 / (self.hidden_size + self.output_size))
        self.W2 = np.random.uniform(-limit2, limit2, (self.hidden_size, self.output_size))
        self.b2 = np.zeros(self.output_size, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Performs the forward inference pass:
        h = tanh(x * W1 + b1)
        y = tanh(h * W2 + b2)

        Args:
            x: 1D array of shape (820,) representing the sensory input vector.

        Returns:
            1D array of shape (4,) with values bounded in [-1.0, 1.0].
            Outputs represent [Surge, Sway, Heave, Yaw].
        """
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input size mismatch: expected {self.input_size}, got {x.shape[0]}")

        # Hidden layer forward pass
        hidden_pre = np.dot(x, self.W1) + self.b1
        hidden_act = np.tanh(hidden_pre)

        # Output layer forward pass
        output_pre = np.dot(hidden_act, self.W2) + self.b2
        output_act = np.tanh(output_pre)

        return output_act

    def get_weights_flat(self) -> np.ndarray:
        """
        Flattens all network parameters into a single continuous 1D array (the genome).
        Order: [W1.flatten(), b1, W2.flatten(), b2] -> Total length: 52,804.
        """
        return np.concatenate([
            self.W1.flatten(),
            self.b1,
            self.W2.flatten(),
            self.b2
        ])

    def set_weights_flat(self, flat_weights: np.ndarray):
        """
        Restores network matrices from a continuous 1D parameter array.
        Essential for evaluating mutated population members in Evolution Strategies.
        """
        flat_weights = np.asarray(flat_weights, dtype=np.float64)
        if flat_weights.shape[0] != self.total_params:
            raise ValueError(f"Weight vector size mismatch: expected {self.total_params}, got {flat_weights.shape[0]}")

        # Slicing index markers
        idx1 = self.w1_size
        idx2 = idx1 + self.b1_size
        idx3 = idx2 + self.w2_size

        self.W1 = flat_weights[:idx1].reshape((self.input_size, self.hidden_size))
        self.b1 = flat_weights[idx1:idx2]
        self.W2 = flat_weights[idx2:idx3].reshape((self.hidden_size, self.output_size))
        self.b2 = flat_weights[idx3:]

    def save(self, filepath: str):
        """
        Serializes the model genome to disk as a binary numpy file.
        """
        flat = self.get_weights_flat()
        np.save(filepath, flat)

    def load(self, filepath: str):
        """
        Loads the model genome from a binary numpy file.
        """
        flat = np.load(filepath)
        self.set_weights_flat(flat)

