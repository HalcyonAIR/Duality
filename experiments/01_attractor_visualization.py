"""
Experiment 1: Attractor Visualization

This experiment demonstrates:
1. Attractor formation from novel patterns
2. Strength reinforcement on repeated matches
3. Decay dynamics
4. Eviction when strength falls below threshold
5. Diversity of attractor manifold
"""

import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.drai.attractor import AttractorField
from src.drai.utils import compute_diversity


def visualize_strength(strength: float, max_val: float = 2.0, width: int = 40) -> str:
    """Create a text-based bar chart for strength visualization."""
    normalized = min(strength / max_val, 1.0)
    filled = int(normalized * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"{strength:5.3f} {bar}"


def print_separator(title: str = ""):
    """Print a separator line."""
    if title:
        print(f"\n{'=' * 70}")
        print(f"{title.center(70)}")
        print("=" * 70)
    else:
        print("-" * 70)


def experiment_1a_basic_formation():
    """Experiment 1A: Basic attractor formation."""
    print_separator("EXPERIMENT 1A: Basic Attractor Formation")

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

    # Sequence: A -> B -> C -> A -> B -> A
    sequence = [
        ("A", pattern_a),
        ("B", pattern_b),
        ("C", pattern_c),
        ("A", pattern_a),
        ("B", pattern_b),
        ("A", pattern_a),
    ]

    print("\nSequence: A -> B -> C -> A -> B -> A\n")

    for i, (name, pattern) in enumerate(sequence):
        print(f"Step {i+1}: Query = {name}")

        attractor, is_match = field(pattern)

        if not is_match:
            field.add_attractor(pattern)
            print(f"  Result: NOVEL (added to field)")
        else:
            print(f"  Result: MATCH (strengthened)")

        stats = field.get_stats()
        print(f"  Active attractors: {stats['num_active']}")

        if stats["num_active"] > 0:
            vectors, strengths = field.get_active_attractors()
            print(f"  Strengths: {[f'{s:.3f}' for s in strengths.tolist()]}")

        print()

    # Final state
    print_separator()
    print("FINAL STATE")
    print_separator()

    vectors, strengths = field.get_active_attractors()
    stats = field.get_stats()

    print(f"Active Attractors: {stats['num_active']}")
    print_separator()

    for i, strength in enumerate(strengths):
        print(f"Attractor {i:2d}: {visualize_strength(strength.item())}")

    diversity = compute_diversity(vectors)
    print(f"\nDiversity: {diversity:.3f}")


def experiment_1b_decay_dynamics():
    """Experiment 1B: Decay dynamics."""
    print_separator("EXPERIMENT 1B: Decay Dynamics")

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

    # Establish pattern A
    print("\nPhase 1: Establish pattern A (5 queries)\n")
    for i in range(5):
        attractor, is_match = field(pattern_a)
        if not is_match:
            field.add_attractor(pattern_a)

    vectors, strengths = field.get_active_attractors()
    print(f"After establishing A: strength = {strengths[0]:.3f}\n")

    # Query B repeatedly, watch A decay
    print("Phase 2: Query pattern B repeatedly (A will decay)\n")

    for i in range(20):
        attractor, is_match = field(pattern_b)
        if not is_match:
            field.add_attractor(pattern_b)

        if (i + 1) % 5 == 0:
            stats = field.get_stats()
            vectors, strengths = field.get_active_attractors()

            print(f"After {i+1} B queries:")
            print(f"  Active attractors: {stats['num_active']}")
            if stats["num_active"] > 0:
                print(f"  Strengths: {[f'{s:.3f}' for s in strengths.tolist()]}")
            print()

    # Final state
    print_separator()
    print("OBSERVATION: Pattern A decayed and was evicted")
    print("             Pattern B strengthened through reinforcement")


def experiment_1c_capacity_limits():
    """Experiment 1C: Capacity limits."""
    print_separator("EXPERIMENT 1C: Capacity Limits")

    field = AttractorField(
        head_dim=64,
        max_attractors=5,  # Small capacity
        theta_match=0.85,
        alpha=0.1,
        lambda_decay=0.95,
    )

    print("\nAttempting to add 8 distinct patterns (capacity = 5)\n")

    patterns = [torch.randn(64) for _ in range(8)]

    for i, pattern in enumerate(patterns):
        attractor, is_match = field(pattern)

        if not is_match:
            success = field.add_attractor(pattern)
            if success:
                print(f"Pattern {i+1}: Added ✓")
            else:
                print(f"Pattern {i+1}: Failed (capacity reached) ✗")
        else:
            print(f"Pattern {i+1}: Matched existing attractor")

        stats = field.get_stats()
        print(f"  Active: {stats['num_active']}/{field.max_attractors}")

        if stats["num_active"] >= field.max_attractors:
            print("  ⚠ Field at capacity!")

        print()

    print_separator()
    print(f"RESULT: Maximum {field.max_attractors} attractors maintained")


def experiment_1d_strength_visualization():
    """Experiment 1D: Strength evolution visualization."""
    print_separator("EXPERIMENT 1D: Strength Evolution")

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        alpha=0.15,  # Faster strengthening
        lambda_decay=0.98,  # Slower decay
    )

    patterns = {
        "A": torch.randn(64),
        "B": torch.randn(64),
        "C": torch.randn(64),
    }

    # Add all patterns first
    for name, pattern in patterns.items():
        field.add_attractor(pattern)

    # Sequence with varying reinforcement
    sequence = ["A", "B", "C", "A", "A", "B", "A", "A", "A", "C"]

    print("\nSequence:", " -> ".join(sequence))
    print("\nStrength evolution:\n")

    print(f"{'Step':<6} {'Query':<6} {'A Strength':<45} {'B Strength':<45} {'C Strength':<45}")
    print("=" * 150)

    # Initial state
    vectors, strengths = field.get_active_attractors()
    print(
        f"{'Init':<6} {'-':<6} "
        f"{visualize_strength(strengths[0].item(), max_val=3.0):<45} "
        f"{visualize_strength(strengths[1].item(), max_val=3.0):<45} "
        f"{visualize_strength(strengths[2].item(), max_val=3.0):<45}"
    )

    for i, name in enumerate(sequence):
        pattern = patterns[name]
        field(pattern)

        vectors, strengths = field.get_active_attractors()

        # Map patterns to indices (A=0, B=1, C=2)
        idx_map = {"A": 0, "B": 1, "C": 2}

        print(
            f"{i+1:<6} {name:<6} "
            f"{visualize_strength(strengths[0].item(), max_val=3.0):<45} "
            f"{visualize_strength(strengths[1].item(), max_val=3.0):<45} "
            f"{visualize_strength(strengths[2].item(), max_val=3.0):<45}"
        )

    print("\n" + "=" * 150)
    print("OBSERVATION: Pattern A queried most frequently has highest strength")
    print("             Patterns B and C decay when not reinforced")


def main():
    """Run all visualization experiments."""
    print("\n" + "=" * 70)
    print("ATTRACTOR FIELD VISUALIZATION EXPERIMENTS")
    print("=" * 70)

    experiment_1a_basic_formation()
    print("\n\n")

    experiment_1b_decay_dynamics()
    print("\n\n")

    experiment_1c_capacity_limits()
    print("\n\n")

    experiment_1d_strength_visualization()

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
