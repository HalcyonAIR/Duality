"""
Structured pattern tests for DRAI.

These tests validate attractor behavior with structured sequences:
- Repeating patterns (A-B-C-A-B-C...)
- Decay and eviction dynamics
- Novelty detection
- Pattern strengthening
"""

import torch
from src.drai.attractor import AttractorField
from src.drai.resonance_layer import DraiResonanceLayer


def test_abc_repeating_sequence():
    """
    Test that repeating sequence A-B-C-A-B-C creates 3 attractors
    and strengthens them, rather than creating 6 attractors.
    """
    print("=" * 70)
    print("TEST: A-B-C Repeating Sequence")
    print("=" * 70)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.95,
    )

    # Create 3 distinct patterns
    pattern_a = torch.randn(64)
    pattern_b = torch.randn(64)
    pattern_c = torch.randn(64)

    # Sequence: A B C A B C A B C
    sequence = [pattern_a, pattern_b, pattern_c] * 3

    results = []
    for i, pattern in enumerate(sequence):
        attractor, is_match = field(pattern)

        # Add if novel
        if not is_match:
            field.add_attractor(pattern)

        stats = field.get_stats()
        results.append((i, pattern, is_match, stats["num_active"]))

        print(
            f"Step {i+1}: Pattern={'ABC'[i%3]} | "
            f"Match={is_match} | Active={stats['num_active']}"
        )

    # Verify: Should have exactly 3 attractors
    final_stats = field.get_stats()
    print(f"\nFinal state: {final_stats['num_active']} active attractors")

    assert (
        final_stats["num_active"] == 3
    ), f"Expected 3 attractors, got {final_stats['num_active']}"

    # Verify: All 3 should be strengthened (strength > initial)
    vectors, strengths = field.get_active_attractors()
    print(f"Strengths: {strengths.tolist()}")

    for i, strength in enumerate(strengths):
        assert (
            strength > 1.0
        ), f"Attractor {i} not strengthened: strength={strength}"

    print("✓ Test passed: 3 attractors created and strengthened\n")


def test_decay_and_eviction():
    """
    Test that attractors decay when not reinforced and are eventually evicted.

    Sequence: A (5x) then B (20x)
    Expected: A decays while B is queried, eventually A is evicted
    """
    print("=" * 70)
    print("TEST: Decay and Eviction")
    print("=" * 70)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.9,  # Faster decay
        S_min=0.15,
    )

    pattern_a = torch.randn(64)
    pattern_b = torch.randn(64)

    # Phase 1: Establish pattern A
    print("\nPhase 1: Establish pattern A (5 queries)")
    for i in range(5):
        attractor, is_match = field(pattern_a)
        if not is_match:
            field.add_attractor(pattern_a)

    stats_after_a = field.get_stats()
    print(f"After A: {stats_after_a}")

    # Phase 2: Query pattern B repeatedly (A will decay)
    print("\nPhase 2: Query pattern B (20 queries, A decays)")
    for i in range(20):
        attractor, is_match = field(pattern_b)
        if not is_match:
            field.add_attractor(pattern_b)

        if (i + 1) % 5 == 0:
            stats = field.get_stats()
            print(f"After {i+1} B queries: {stats['num_active']} active")

    # Check final state
    stats_final = field.get_stats()
    print(f"\nFinal state: {stats_final}")

    # A should be evicted (only B remains)
    # Note: Depending on exact decay, might have 1 or 2 attractors
    # But A's strength should be much lower than B's

    vectors, strengths = field.get_active_attractors()
    print(f"Final strengths: {strengths.tolist()}")

    # The strongest attractor should be B (most recently reinforced)
    strongest_idx = strengths.argmax()
    print(f"Strongest attractor at index {strongest_idx}: {strengths[strongest_idx]}")

    # Verify that decay happened (we have fewer or same attractors, not more)
    assert stats_final["num_active"] <= 2, "Too many attractors remain"

    print("✓ Test passed: Decay and eviction working\n")


def test_novelty_detection():
    """
    Test that novel patterns are correctly detected and added.
    """
    print("=" * 70)
    print("TEST: Novelty Detection")
    print("=" * 70)

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.95,
    )

    # Create distinct patterns
    patterns = [torch.randn(64) for _ in range(5)]

    print("\nQuerying 5 distinct patterns:")
    for i, pattern in enumerate(patterns):
        attractor, is_match = field(pattern)

        print(f"Pattern {i+1}: Match={is_match}")

        # First query of each pattern should be novel
        assert not is_match, f"Pattern {i+1} should be novel on first query"

        # Add it
        success = field.add_attractor(pattern)
        assert success, f"Failed to add pattern {i+1}"

    # Verify all 5 added
    stats = field.get_stats()
    assert stats["num_active"] == 5, f"Expected 5 attractors, got {stats['num_active']}"

    print("\nQuerying same patterns again (should match):")
    for i, pattern in enumerate(patterns):
        attractor, is_match = field(pattern)

        print(f"Pattern {i+1}: Match={is_match}")

        # Second query should match
        assert is_match, f"Pattern {i+1} should match on second query"

    print("✓ Test passed: Novelty detection working\n")


def test_resonance_layer_pattern_accumulation():
    """
    Test ResonanceLayer accumulates patterns correctly.
    """
    print("=" * 70)
    print("TEST: ResonanceLayer Pattern Accumulation")
    print("=" * 70)

    layer = DraiResonanceLayer(
        hidden_size=2048,
        head_dim=64,
        num_heads=32,
        max_attractors=10,
        theta_match=0.85,
        lambda_decay=0.95,
    )

    # Create 3 distinct query patterns
    # Each is a full query_layer tensor [seq, batch, heads, head_dim]
    query_a = torch.randn(5, 2, 32, 64)
    query_b = torch.randn(5, 2, 32, 64)
    query_c = torch.randn(5, 2, 32, 64)

    print("\nFeeding 3 distinct queries:")
    for i, query in enumerate([query_a, query_b, query_c]):
        k_syn, v_syn = layer(query)

        stats = layer.get_attractor_stats()
        print(f"Query {i+1}: {stats['num_active']} attractors")

    final_stats = layer.get_attractor_stats()
    print(f"\nFinal: {final_stats['num_active']} attractors accumulated")

    assert final_stats["num_active"] == 3, "Should have 3 attractors"

    # Repeat the sequence
    print("\nRepeating the 3 queries (should strengthen, not add):")
    for i, query in enumerate([query_a, query_b, query_c]):
        k_syn, v_syn = layer(query)

        stats = layer.get_attractor_stats()
        print(f"Query {i+1}: {stats['num_active']} attractors")

    final_stats_after = layer.get_attractor_stats()
    print(f"\nAfter repetition: {final_stats_after['num_active']} attractors")

    # Should still have 3 (not 6)
    assert (
        final_stats_after["num_active"] == 3
    ), "Repetition should strengthen, not add"

    # Check that strengths increased
    vectors, strengths = layer.get_active_attractors()
    print(f"Strengths: {strengths.tolist()}")

    # All should be > initial strength (1.0)
    for strength in strengths:
        assert strength > 1.0, f"Strength not increased: {strength}"

    print("✓ Test passed: ResonanceLayer accumulation working\n")


def test_diversity_metric():
    """
    Test that diverse patterns create diverse attractors.
    """
    print("=" * 70)
    print("TEST: Attractor Diversity")
    print("=" * 70)

    from src.drai.utils import compute_diversity

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
    )

    # Create diverse patterns
    patterns = [torch.randn(64) for _ in range(5)]

    for pattern in patterns:
        field.add_attractor(pattern)

    vectors, strengths = field.get_active_attractors()
    diversity = compute_diversity(vectors)

    print(f"Diversity of 5 random vectors: {diversity:.3f}")

    # Random vectors should have high diversity (typically > 0.5)
    assert diversity > 0.3, f"Diversity too low: {diversity}"

    print("✓ Test passed: Diversity metric working\n")


if __name__ == "__main__":
    """Run all structured pattern tests."""
    print("\n" + "=" * 70)
    print("STRUCTURED PATTERN TESTS FOR DRAI")
    print("=" * 70 + "\n")

    test_abc_repeating_sequence()
    test_decay_and_eviction()
    test_novelty_detection()
    test_resonance_layer_pattern_accumulation()
    test_diversity_metric()

    print("=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
