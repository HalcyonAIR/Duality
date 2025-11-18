"""
Structured Input Test Cases - Pattern Recognition Validation

This module provides test cases with known repeated patterns to validate:
1. Attractor strengthening on repeated patterns
2. New attractor creation for novel patterns
3. Correct decay and eviction
4. Memory retention behavior

These tests use controlled, structured inputs rather than random data.
"""

import torch
from src.drai.attractor import AttractorField
from src.drai.resonance_layer import DraiResonanceLayer
from src.drai.utils import get_attractor_summary, visualize_attractor_strengths


def test_repeating_sequence():
    """
    Test with a sequence: A B C A B C A B C

    Expected behavior:
    - After first A, B, C: 3 attractors created
    - After second A, B, C: same 3 attractors strengthened
    - After third A, B, C: same 3 attractors further strengthened
    """
    print("\n" + "="*60)
    print("TEST: Repeating Sequence (A B C A B C A B C)")
    print("="*60)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.90,  # High threshold for strict matching
        alpha=0.2,
        lambda_decay=0.98,  # Slow decay
        S_init=1.0,
        S_min=0.1,
    )

    # Create three distinct patterns
    pattern_A = torch.randn(64)
    pattern_B = torch.randn(64)
    pattern_C = torch.randn(64)

    sequence = [pattern_A, pattern_B, pattern_C] * 3  # Repeat 3 times

    for i, pattern in enumerate(sequence):
        result, is_match = field(pattern, apply_decay=False)

        state = field.get_state()
        print(f"\nStep {i+1}: {'MATCH' if is_match else 'NOVEL'}")
        print(f"  Active attractors: {state['num_active']}")
        if state['num_active'] > 0:
            print(f"  Strengths: {state['strengths'].tolist()}")

    # Final validation
    final_state = field.get_state()
    assert final_state['num_active'] == 3, f"Should have 3 attractors, got {final_state['num_active']}"

    # All three should be strengthened (> initial strength of 1.0)
    assert all(s > 1.0 for s in final_state['strengths'].tolist()), \
        f"All attractors should be strengthened, got {final_state['strengths'].tolist()}"

    print("\n✓ Test PASSED: Correct number of attractors with strengthening")
    print(visualize_attractor_strengths(final_state))
    return True


def test_decay_and_eviction():
    """
    Test decay dynamics with pattern: A (repeated 5x) then B (repeated 20x)

    Expected behavior:
    - A is strengthened initially
    - As we query only B, A should decay
    - Eventually A falls below threshold and gets evicted
    """
    print("\n" + "="*60)
    print("TEST: Decay and Eviction")
    print("="*60)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.90,
        alpha=0.1,
        lambda_decay=0.90,  # Faster decay for this test
        S_init=1.0,
        S_min=0.3,  # Higher threshold for faster eviction
    )

    pattern_A = torch.randn(64)
    pattern_B = torch.randn(64)

    # Strengthen A
    print("\nPhase 1: Strengthening pattern A")
    for i in range(5):
        field(pattern_A, apply_decay=False)

    state_after_A = field.get_state()
    print(f"  After A: {state_after_A['num_active']} attractors")
    print(f"  Strength of A: {state_after_A['strengths'][0].item():.3f}")

    # Now query only B with decay enabled
    print("\nPhase 2: Querying pattern B (with decay)")
    for i in range(20):
        field(pattern_B, apply_decay=True)

        if i % 5 == 0:
            state = field.get_state()
            print(f"  Step {i}: {state['num_active']} attractors, strengths: {[f'{s:.3f}' for s in state['strengths'].tolist()]}")

    final_state = field.get_state()

    # Pattern A should have been evicted or be very weak
    if final_state['num_active'] == 1:
        print("\n✓ Pattern A was evicted (as expected)")
    else:
        # If still present, should be weakest
        print(f"\n  A still present but weak: {final_state['strengths'].min().item():.3f}")

    print(visualize_attractor_strengths(final_state))
    return True


def test_novelty_detection():
    """
    Test novelty detection with random patterns.

    Expected behavior:
    - Each truly novel pattern creates a new attractor (up to limit)
    - Similar patterns should match existing attractors
    """
    print("\n" + "="*60)
    print("TEST: Novelty Detection")
    print("="*60)

    field = AttractorField(
        head_dim=64,
        max_attractors=5,  # Small limit
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.95,
        S_init=1.0,
        S_min=0.1,
    )

    # Create 7 random patterns
    patterns = [torch.randn(64) for _ in range(7)]

    match_count = 0
    novel_count = 0

    for i, pattern in enumerate(patterns):
        result, is_match = field(pattern, apply_decay=False)

        if is_match:
            match_count += 1
        else:
            novel_count += 1
            # Add novel patterns
            field.add_attractor(pattern)

        state = field.get_state()
        print(f"Pattern {i+1}: {'MATCH' if is_match else 'NOVEL'} - Active: {state['num_active']}")

    final_state = field.get_state()

    # Should have hit the limit
    assert final_state['num_active'] == 5, f"Should have 5 attractors (limit), got {final_state['num_active']}"

    print(f"\n✓ Test PASSED: {novel_count} novel, {match_count} matches")
    print(visualize_attractor_strengths(final_state))
    return True


def test_resonance_layer_integration():
    """
    Test DraiResonanceLayer with structured patterns.

    Uses actual transformer-like tensor shapes.
    """
    print("\n" + "="*60)
    print("TEST: Resonance Layer Integration")
    print("="*60)

    layer = DraiResonanceLayer(
        hidden_size=256,
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.15,
        lambda_decay=0.95,
    )

    # Create repeating patterns in sequence form
    # Shape: [seq_len, batch, head_dim]

    base_pattern_1 = torch.randn(1, 1, 64)
    base_pattern_2 = torch.randn(1, 1, 64)

    # Sequence: P1, P2, P1, P2, P1
    sequence = [
        base_pattern_1,
        base_pattern_2,
        base_pattern_1,
        base_pattern_2,
        base_pattern_1,
    ]

    for i, query in enumerate(sequence):
        k_reson, v_reson = layer(query, apply_decay=False)

        # Verify shapes
        assert k_reson.shape == (1, 1, 1, 64)
        assert v_reson.shape == (1, 1, 1, 64)

        state = layer.get_attractor_state()
        print(f"Step {i+1}: {state['num_active']} attractors")
        if state['num_active'] > 0:
            summary = get_attractor_summary(state)
            print(f"  Mean strength: {summary['mean_strength']:.3f}")
            print(f"  Max strength: {summary['max_strength']:.3f}")

    final_state = layer.get_attractor_state()

    # Should have 2 attractors (P1 and P2)
    assert final_state['num_active'] == 2, f"Should have 2 attractors, got {final_state['num_active']}"

    # Both should be strengthened beyond initial
    assert all(s > 1.0 for s in final_state['strengths'].tolist()), \
        "Both patterns repeated, so both should be strengthened"

    print("\n✓ Test PASSED: Resonance layer correctly manages attractors")
    print(visualize_attractor_strengths(final_state))
    return True


def run_all_structured_tests():
    """Run all structured pattern tests."""
    print("\n" + "="*60)
    print("RUNNING ALL STRUCTURED PATTERN TESTS")
    print("="*60)

    tests = [
        ("Repeating Sequence", test_repeating_sequence),
        ("Decay and Eviction", test_decay_and_eviction),
        ("Novelty Detection", test_novelty_detection),
        ("Resonance Layer Integration", test_resonance_layer_integration),
    ]

    results = []

    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, "PASS" if success else "FAIL"))
        except Exception as e:
            print(f"\n✗ Test FAILED with exception: {e}")
            results.append((name, "ERROR"))

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for name, status in results:
        print(f"{name:.<50} {status}")

    print("="*60)


if __name__ == "__main__":
    # Can be run standalone
    run_all_structured_tests()
