"""
Experiment 2: Pattern Recognition Performance

Tests DRAI's ability to recognize and distinguish patterns.
Compares against baseline (no memory).

Usage:
    python experiments/02_pattern_recognition.py
"""

import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from drai import DraiResonanceLayer, get_attractor_summary


def create_pattern_bank(num_patterns=10, head_dim=64, noise_level=0.0):
    """
    Create a bank of distinct patterns.

    Args:
        num_patterns: Number of unique patterns
        head_dim: Dimension of each pattern
        noise_level: Standard deviation of noise to add (0 = clean)

    Returns:
        List of pattern tensors
    """
    patterns = []
    for i in range(num_patterns):
        # Create base pattern
        pattern = torch.randn(head_dim)
        pattern = pattern / pattern.norm()  # Normalize

        # Add optional noise
        if noise_level > 0:
            noise = torch.randn(head_dim) * noise_level
            pattern = pattern + noise
            pattern = pattern / pattern.norm()

        patterns.append(pattern)

    return patterns


def test_recall_accuracy(layer, patterns, num_repeats=3):
    """
    Test if layer can distinguish repeated patterns.

    Args:
        layer: DraiResonanceLayer instance
        patterns: List of pattern tensors
        num_repeats: How many times to repeat the sequence

    Returns:
        Dictionary with metrics
    """
    sequence = patterns * num_repeats
    total_queries = len(sequence)

    # Track metrics
    novel_count = 0
    match_count = 0

    for i, pattern in enumerate(sequence):
        # Expand to proper shape [seq_len=1, batch=1, head_dim]
        query = pattern.unsqueeze(0).unsqueeze(0)

        # Process through layer
        k_reson, v_reson = layer(query, apply_decay=False)

        # Check if it matched (by examining attractor count)
        state_before = layer.get_attractor_state()
        current_num = state_before['num_active']

        # Heuristic: if num_active increased, it was novel
        if i > 0 and current_num > prev_num:
            novel_count += 1
        elif i > 0:
            match_count += 1

        prev_num = current_num

    final_state = layer.get_attractor_state()
    summary = get_attractor_summary(final_state)

    # Expected: After first pass, all should match
    expected_attractors = len(patterns)
    expected_matches = total_queries - expected_attractors

    return {
        'total_queries': total_queries,
        'novel_detected': novel_count,
        'matches_detected': match_count,
        'final_attractors': summary['num_active'],
        'expected_attractors': expected_attractors,
        'mean_strength': summary['mean_strength'],
        'diversity': summary['diversity'],
    }


def experiment_clean_patterns():
    """Test with clean, distinct patterns."""
    print("\n" + "="*70)
    print("EXPERIMENT 2A: Clean Pattern Recognition")
    print("="*70)

    layer = DraiResonanceLayer(
        hidden_size=256,
        head_dim=64,
        max_attractors=32,
        theta_match=0.85,
        alpha=0.2,
        lambda_decay=0.98,
    )

    patterns = create_pattern_bank(num_patterns=5, head_dim=64, noise_level=0.0)

    print(f"\nPattern bank: {len(patterns)} distinct patterns")
    print("Sequence: 3 repetitions of the pattern bank")
    print()

    metrics = test_recall_accuracy(layer, patterns, num_repeats=3)

    print("RESULTS:")
    print(f"  Total queries: {metrics['total_queries']}")
    print(f"  Novel detected: {metrics['novel_detected']}")
    print(f"  Matches detected: {metrics['matches_detected']}")
    print(f"  Final attractors: {metrics['final_attractors']}")
    print(f"  Expected attractors: {metrics['expected_attractors']}")
    print(f"  Mean strength: {metrics['mean_strength']:.3f}")
    print(f"  Diversity: {metrics['diversity']:.3f}")

    # Validation
    if metrics['final_attractors'] == metrics['expected_attractors']:
        print("\n✓ PASS: Correct number of attractors formed")
    else:
        print(f"\n✗ FAIL: Expected {metrics['expected_attractors']}, got {metrics['final_attractors']}")

    return metrics


def experiment_noisy_patterns():
    """Test with noisy patterns (robustness)."""
    print("\n" + "="*70)
    print("EXPERIMENT 2B: Noisy Pattern Recognition")
    print("="*70)

    layer = DraiResonanceLayer(
        hidden_size=256,
        head_dim=64,
        max_attractors=32,
        theta_match=0.80,  # Lower threshold for noisy data
        alpha=0.15,
        lambda_decay=0.98,
    )

    patterns = create_pattern_bank(num_patterns=5, head_dim=64, noise_level=0.1)

    print(f"\nPattern bank: {len(patterns)} patterns (with noise std=0.1)")
    print("Sequence: 3 repetitions")
    print()

    metrics = test_recall_accuracy(layer, patterns, num_repeats=3)

    print("RESULTS:")
    print(f"  Total queries: {metrics['total_queries']}")
    print(f"  Novel detected: {metrics['novel_detected']}")
    print(f"  Matches detected: {metrics['matches_detected']}")
    print(f"  Final attractors: {metrics['final_attractors']}")
    print(f"  Expected attractors: {metrics['expected_attractors']}")
    print(f"  Mean strength: {metrics['mean_strength']:.3f}")
    print(f"  Diversity: {metrics['diversity']:.3f}")

    return metrics


def experiment_scaling():
    """Test with increasing number of patterns."""
    print("\n" + "="*70)
    print("EXPERIMENT 2C: Scaling Test")
    print("="*70)

    results = []

    for num_patterns in [5, 10, 20, 30]:
        layer = DraiResonanceLayer(
            hidden_size=256,
            head_dim=64,
            max_attractors=64,
            theta_match=0.85,
            alpha=0.15,
            lambda_decay=0.98,
        )

        patterns = create_pattern_bank(num_patterns=num_patterns, head_dim=64)
        metrics = test_recall_accuracy(layer, patterns, num_repeats=2)

        results.append((num_patterns, metrics))

        print(f"\n{num_patterns} patterns:")
        print(f"  Final attractors: {metrics['final_attractors']}/{metrics['expected_attractors']}")
        print(f"  Mean strength: {metrics['mean_strength']:.3f}")
        print(f"  Diversity: {metrics['diversity']:.3f}")

    print("\n" + "="*70)
    print("SCALING SUMMARY")
    print("="*70)
    print(f"{'Patterns':<12} {'Attractors':<15} {'Mean Strength':<15} {'Diversity'}")
    print("-"*70)
    for num_patterns, metrics in results:
        print(f"{num_patterns:<12} "
              f"{metrics['final_attractors']}/{metrics['expected_attractors']:<10} "
              f"{metrics['mean_strength']:<15.3f} "
              f"{metrics['diversity']:.3f}")

    return results


def run_all_experiments():
    """Run all pattern recognition experiments."""
    print("\n" + "="*70)
    print("PATTERN RECOGNITION EXPERIMENTS")
    print("="*70)

    metrics1 = experiment_clean_patterns()
    metrics2 = experiment_noisy_patterns()
    results3 = experiment_scaling()

    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*70)


if __name__ == "__main__":
    run_all_experiments()
