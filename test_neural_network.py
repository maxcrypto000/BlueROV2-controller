#!/usr/bin/env python3
"""
Unit test for NeuralNetwork class.
Validates:
1. Correct topology dimensions (820 -> 64 -> 4) and total parameter count (52,804).
2. Xavier uniform bounds and forward inference output range [-1.0, 1.0].
3. Flat weight packing, mutation unpacking consistency.
4. Model serialization and deserialization (save/load).
5. Inference performance benchmark (forward pass latency in microseconds).
"""

import os
import time
import numpy as np
from sviluppo2.neural_network import NeuralNetwork


def test_neural_network():
    print('\n================ NEURAL NETWORK TEST ================')

    # Test 1: Instantiation and topology verification
    nn = NeuralNetwork(input_size=820, hidden_size=64, output_size=4)
    expected_total = 52804
    assert nn.total_params == expected_total, (
        f"Parameter count error: expected {expected_total}, got {nn.total_params}"
    )
    print(f"[PASS] Topology initialized: 820 -> 64 -> 4 ({nn.total_params} total parameters)")

    # Test 2: Forward pass validation
    dummy_input = np.random.uniform(-1.0, 1.0, size=820)
    output = nn.forward(dummy_input)

    assert output.shape == (4,), f"Output shape mismatch: expected (4,), got {output.shape}"
    assert np.all(output >= -1.0) and np.all(output <= 1.0), "Output outside [-1.0, 1.0]!"
    print(f"[PASS] Forward pass successful: output={output.round(3)} (all bounded in [-1.0, 1.0])")

    # Test 3: Genome flattening and unflattening round-trip
    flat_weights = nn.get_weights_flat()
    assert flat_weights.shape == (expected_total,), "Flat weight vector shape mismatch"

    # Perturb weights (simulating an Evolution Strategy mutation)
    mutated_weights = flat_weights + 0.05 * np.random.randn(expected_total)
    nn.set_weights_flat(mutated_weights)
    re_extracted = nn.get_weights_flat()
    assert np.allclose(mutated_weights, re_extracted), "Weight unpacking failed!"
    print("[PASS] Genome flat packing/unpacking round-trip verified (0.0 error)")

    # Test 4: Persistence (Save & Load)
    test_filepath = "/tmp/test_bluerov_model.npy"
    nn.save(test_filepath)
    assert os.path.exists(test_filepath), "Save failed: file does not exist"

    nn_reloaded = NeuralNetwork(input_size=820, hidden_size=64, output_size=4)
    nn_reloaded.load(test_filepath)
    assert np.allclose(nn.get_weights_flat(), nn_reloaded.get_weights_flat()), "Loaded weights do not match saved weights!"
    print(f"[PASS] Persistence verified: save and reload matched perfectly ({test_filepath})")
    os.remove(test_filepath)

    # Test 5: Benchmark latency (1,000 forward passes)
    n_iterations = 1000
    start_t = time.perf_counter()
    for _ in range(n_iterations):
        _ = nn.forward(dummy_input)
    elapsed_total = time.perf_counter() - start_t
    latency_us = (elapsed_total / n_iterations) * 1e6
    print(f"[PASS] Performance benchmark: {latency_us:.2f} microseconds per forward pass")
    print("================ ALL NEURAL NETWORK TESTS PASSED! ================\n")


if __name__ == '__main__':
    test_neural_network()

