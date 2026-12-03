#!/usr/bin/env python3
"""
Unit tests for NeuralNetwork (80 -> 32 -> 4, 2,724 parameters).
"""

import os
import time
import numpy as np
from sviluppo2.neural_network import NeuralNetwork


def test_neural_network():
    print('\n================ NEURAL NETWORK TEST ================')
    nn = NeuralNetwork(input_size=80, hidden_size=32, output_size=4)
    expected_total = 2724
    assert nn.total_params == expected_total, f'Expected {expected_total}, got {nn.total_params}'
    print(f'[PASS] Topology initialized: 80 -> 32 -> 4 ({nn.total_params} parameters)')

    dummy_input = np.random.uniform(-1.0, 1.0, size=80)
    output = nn.forward(dummy_input)
    assert output.shape == (4,) and np.all(output >= -1.0) and np.all(output <= 1.0)
    print(f'[PASS] Forward pass bounded in [-1, 1]: {output.round(3)}')

    flat_weights = nn.get_weights_flat()
    assert flat_weights.shape == (expected_total,)
    mutated = flat_weights + 0.05 * np.random.randn(expected_total)
    nn.set_weights_flat(mutated)
    assert np.allclose(mutated, nn.get_weights_flat())
    print('[PASS] Genome flat pack/unpack round-trip verified')

    test_filepath = '/tmp/test_bluerov_model.npy'
    nn.save(test_filepath)
    nn_reloaded = NeuralNetwork(input_size=80, hidden_size=32, output_size=4)
    nn_reloaded.load(test_filepath)
    assert np.allclose(nn.get_weights_flat(), nn_reloaded.get_weights_flat())
    os.remove(test_filepath)
    print('[PASS] Save/load persistence verified')

    n_iters = 1000
    t0 = time.perf_counter()
    for _ in range(n_iters):
        nn.forward(dummy_input)
    latency_us = (time.perf_counter() - t0) * 1e6 / n_iters
    print(f'[PASS] Forward latency: {latency_us:.2f} us/call')
    print('================ ALL NEURAL NETWORK TESTS PASSED! ================\n')


if __name__ == '__main__':
    test_neural_network()
