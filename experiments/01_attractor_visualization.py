"""
Experiment 1: Attractor Formation and Visualization

This experiment visualizes how attractors form, strengthen, and decay over time.
Run this to understand the basic dynamics of the DRAI system.

Usage:
    python experiments/01_attractor_visualization.py

Generates:
    - Console output showing attractor evolution
    - (Future) Plots showing strength over time
"""

import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from drai import AttractorField, get_attractor_summary, visualize_attractor_strengths


def experiment_basic_formation():
    """Visualize basic attractor formation with 3 patterns."""
    print("\n" + "="*70)
    print("EXPERIMENT 1A: Basic Attractor Formation")
    print("="*70)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.15,
        lambda_decay=0.95,
        S_init=1.0,
        S_min=0.1,
    )

    # Create three distinct patterns
    patterns = {
        'A': torch.randn(64),
        'B': torch.randn(64),
        'C': torch.randn(64),
    }

    # Normalize for consistent similarity measurements
    for key in patterns:
        patterns[key] = patterns[key] / patterns[key].norm()

    # Sequence: A B C A B A (emphasize A)
    sequence = ['A', 'B', 'C', 'A', 'B', 'A']

    print("\nSequence:", ' -> '.join(sequence))
    print("\n" + "-"*70)

    for step, pattern_name in enumerate(sequence):
        pattern = patterns[pattern_name]
        result, is_match = field(pattern, apply_decay=False)

        print(f"\nStep {step + 1}: Query = {pattern_name}")
        print(f"  Result: {'MATCH' if is_match else 'NOVEL'}")

        state = field.get_state()
        summary = get_attractor_summary(state)

        print(f"  Active attractors: {summary['num_active']}")
        print(f"  Mean strength: {summary['mean_strength']:.3f}")
        print(f"  Max strength: {summary['max_strength']:.3f}")

        if summary['num_active'] > 0:
            print(f"  Individual strengths: {[f'{s:.3f}' for s in state['strengths'].tolist()]}")

    print("\n" + "="*70)
    print("FINAL STATE")
    print("="*70)
    final_state = field.get_state()
    print(visualize_attractor_strengths(final_state))
    print(f"\nDiversity: {get_attractor_summary(final_state)['diversity']:.3f}")

    return field, patterns


def experiment_decay_dynamics():
    """Visualize decay over time with infrequent queries."""
    print("\n" + "="*70)
    print("EXPERIMENT 1B: Decay Dynamics")
    print("="*70)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.2,
        lambda_decay=0.90,  # Faster decay
        S_init=1.5,
        S_min=0.2,
    )

    pattern_A = torch.randn(64)
    pattern_B = torch.randn(64)

    # Phase 1: Build up A
    print("\nPhase 1: Strengthening pattern A (5 queries)")
    for i in range(5):
        field(pattern_A, apply_decay=False)

    state1 = field.get_state()
    print(f"  Strength after buildup: {state1['strengths'][0].item():.3f}")

    # Phase 2: Query B with decay enabled
    print("\nPhase 2: Querying different pattern B (with decay)")

    decay_steps = [0, 5, 10, 15, 20, 25]
    strength_history = []

    for step in range(26):
        field(pattern_B, apply_decay=True)

        state = field.get_state()

        if step in decay_steps:
            if state['num_active'] > 0:
                # Find A's strength (should be decaying)
                min_strength = state['strengths'].min().item()
                strength_history.append((step, min_strength))
                print(f"  Step {step}: Min strength = {min_strength:.3f}, Active = {state['num_active']}")
            else:
                print(f"  Step {step}: All attractors evicted")
                break

    print("\n" + "="*70)
    print("DECAY TRAJECTORY")
    print("="*70)
    for step, strength in strength_history:
        bar = "█" * int(strength * 30)
        print(f"  Step {step:2d}: {strength:.3f} {bar}")

    return strength_history


def experiment_capacity_limits():
    """Test behavior when approaching max_attractors limit."""
    print("\n" + "="*70)
    print("EXPERIMENT 1C: Capacity Limits")
    print("="*70)

    field = AttractorField(
        head_dim=64,
        max_attractors=5,  # Small limit
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.95,
        S_init=1.0,
        S_min=0.1,
    )

    print(f"\nMax attractors: {field.max_attractors}")
    print("Creating 8 distinct random patterns...\n")

    patterns = [torch.randn(64) for _ in range(8)]

    for i, pattern in enumerate(patterns):
        result, is_match = field(pattern, apply_decay=False)

        if not is_match:
            success = field.add_attractor(pattern)
            status = "Added" if success else "Rejected (FULL)"
        else:
            status = "Matched existing"

        state = field.get_state()
        print(f"Pattern {i+1}: {status} - Active: {state['num_active']}/{field.max_attractors}")

    print("\n" + "="*70)
    print("FINAL STATE")
    print("="*70)
    final_state = field.get_state()
    print(visualize_attractor_strengths(final_state))

    return field


def run_all_experiments():
    """Run all visualization experiments."""
    print("\n" + "="*70)
    print("DRAI ATTRACTOR VISUALIZATION EXPERIMENTS")
    print("="*70)

    field1, patterns1 = experiment_basic_formation()

    decay_history = experiment_decay_dynamics()

    field3 = experiment_capacity_limits()

    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*70)


if __name__ == "__main__":
    run_all_experiments()
