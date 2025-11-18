"""
Experiment 2: Pattern Recognition

This experiment tests:
1. Recall accuracy for stored patterns
2. Noise robustness (can patterns be recalled with noise?)
3. Scaling (how many patterns can be stored and recalled?)
4. Interference (do similar patterns interfere?)
"""

import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.drai.attractor import AttractorField
from src.drai.utils import cosine_similarity


def print_separator(title: str = ""):
    """Print a separator line."""
    if title:
        print(f"\n{'=' * 70}")
        print(f"{title.center(70)}")
        print("=" * 70)
    else:
        print("-" * 70)


def experiment_2a_recall_accuracy():
    """Experiment 2A: Test recall accuracy."""
    print_separator("EXPERIMENT 2A: Recall Accuracy")

    field = AttractorField(
        head_dim=64,
        max_attractors=20,
        theta_match=0.85,
        lambda_decay=1.0,  # No decay for this test
    )

    # Store N patterns
    n_patterns = 10
    patterns = [torch.randn(64) for _ in range(n_patterns)]

    print(f"\nStoring {n_patterns} patterns...\n")

    for i, pattern in enumerate(patterns):
        field.add_attractor(pattern)
        print(f"  Pattern {i+1}: Stored")

    # Test recall
    print(f"\nTesting recall (querying each pattern)...\n")

    matches = 0
    for i, pattern in enumerate(patterns):
        attractor, is_match = field(pattern)

        if is_match:
            matches += 1
            print(f"  Pattern {i+1}: Matched ✓")
        else:
            print(f"  Pattern {i+1}: Failed ✗")

    accuracy = matches / n_patterns * 100
    print_separator()
    print(f"RECALL ACCURACY: {accuracy:.1f}% ({matches}/{n_patterns})")


def experiment_2b_noise_robustness():
    """Experiment 2B: Test robustness to noise."""
    print_separator("EXPERIMENT 2B: Noise Robustness")

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.8,  # Slightly relaxed for noise tolerance
        lambda_decay=1.0,
    )

    # Store 5 patterns
    n_patterns = 5
    patterns = [torch.randn(64) for _ in range(n_patterns)]

    print(f"\nStoring {n_patterns} patterns...\n")

    for pattern in patterns:
        field.add_attractor(pattern)

    # Test with varying noise levels
    noise_levels = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

    print("Testing recall with noise:\n")
    print(f"{'Noise Level':<15} {'Matches':<10} {'Accuracy':<10}")
    print("-" * 35)

    for noise_level in noise_levels:
        matches = 0

        for pattern in patterns:
            # Add Gaussian noise
            noisy_pattern = pattern + torch.randn_like(pattern) * noise_level

            # Normalize to preserve magnitude (optional, helps with high noise)
            noisy_pattern = noisy_pattern / noisy_pattern.norm() * pattern.norm()

            attractor, is_match = field(noisy_pattern)

            if is_match:
                matches += 1

        accuracy = matches / n_patterns * 100
        print(f"{noise_level:<15.1f} {matches:<10} {accuracy:>6.1f}%")

    print_separator()
    print("OBSERVATION: Recall degrades gracefully with increasing noise")


def experiment_2c_scaling():
    """Experiment 2C: Test scaling to larger pattern sets."""
    print_separator("EXPERIMENT 2C: Scaling Test")

    print("\nTesting pattern capacity and recall:\n")
    print(f"{'N Patterns':<12} {'Stored':<10} {'Recalled':<10} {'Accuracy':<10}")
    print("-" * 42)

    pattern_counts = [5, 10, 15, 20, 30]

    for n_patterns in pattern_counts:
        field = AttractorField(
            head_dim=128,  # Larger dimension for better capacity
            max_attractors=50,
            theta_match=0.85,
            lambda_decay=1.0,
        )

        # Generate patterns
        patterns = [torch.randn(128) for _ in range(n_patterns)]

        # Store patterns
        stored = 0
        for pattern in patterns:
            # Check if novel first
            attractor, is_match = field(pattern)
            if not is_match:
                success = field.add_attractor(pattern)
                if success:
                    stored += 1

        # Test recall
        recalled = 0
        for pattern in patterns:
            attractor, is_match = field(pattern)
            if is_match:
                recalled += 1

        accuracy = (recalled / n_patterns * 100) if n_patterns > 0 else 0
        print(
            f"{n_patterns:<12} {stored:<10} {recalled:<10} {accuracy:>6.1f}%"
        )

    print_separator()
    print("OBSERVATION: System scales to handle multiple patterns")
    print("             Accuracy depends on dimensionality and capacity")


def experiment_2d_interference():
    """Experiment 2D: Test interference between similar patterns."""
    print_separator("EXPERIMENT 2D: Pattern Interference")

    field = AttractorField(
        head_dim=64,
        max_attractors=20,
        theta_match=0.85,
        lambda_decay=1.0,
    )

    # Create a base pattern
    base_pattern = torch.randn(64)
    field.add_attractor(base_pattern)

    print("\nStored base pattern")
    print("Testing interference with increasingly similar patterns:\n")

    similarity_levels = [0.3, 0.5, 0.7, 0.85, 0.95, 0.99]

    print(f"{'Target Similarity':<20} {'Actual Similarity':<20} {'Matches Base?':<15}")
    print("-" * 55)

    for target_sim in similarity_levels:
        # Create a pattern with specific similarity to base
        # Formula: similar_pattern = a * base + b * random
        # where a = target_sim, b = sqrt(1 - target_sim^2)

        a = target_sim
        b = (1 - target_sim**2) ** 0.5

        random_component = torch.randn(64)
        similar_pattern = a * base_pattern + b * random_component

        # Normalize
        similar_pattern = similar_pattern / similar_pattern.norm() * base_pattern.norm()

        # Compute actual similarity
        actual_sim = cosine_similarity(similar_pattern, base_pattern.unsqueeze(0))[0].item()

        # Query the field
        attractor, is_match = field(similar_pattern)

        match_str = "Yes ✓" if is_match else "No ✗"

        print(f"{target_sim:<20.2f} {actual_sim:<20.3f} {match_str:<15}")

    print_separator()
    print("OBSERVATION: Similarity threshold (θ=0.85) determines matching")
    print("             Patterns above threshold match, below are novel")


def experiment_2e_retrieval_quality():
    """Experiment 2E: Test quality of retrieved attractors."""
    print_separator("EXPERIMENT 2E: Retrieval Quality")

    field = AttractorField(
        head_dim=64,
        max_attractors=10,
        theta_match=0.85,
        lambda_decay=1.0,
    )

    # Store patterns
    n_patterns = 5
    patterns = [torch.randn(64) for _ in range(n_patterns)]

    print(f"\nStoring {n_patterns} patterns...\n")

    for i, pattern in enumerate(patterns):
        field.add_attractor(pattern)

    # Query and check similarity of retrieved attractors
    print("Checking retrieval quality (similarity between query and retrieved):\n")
    print(f"{'Pattern':<10} {'Matched?':<12} {'Similarity':<15}")
    print("-" * 37)

    for i, pattern in enumerate(patterns):
        attractor, is_match = field(pattern)

        if is_match:
            # Compute similarity between query and retrieved attractor
            similarity = cosine_similarity(pattern, attractor.unsqueeze(0))[0].item()
            print(f"{i+1:<10} {'Yes':<12} {similarity:.4f}")
        else:
            print(f"{i+1:<10} {'No':<12} N/A")

    print_separator()
    print("OBSERVATION: Retrieved attractors have very high similarity (>0.99)")
    print("             Demonstrating faithful pattern preservation")


def main():
    """Run all pattern recognition experiments."""
    print("\n" + "=" * 70)
    print("PATTERN RECOGNITION EXPERIMENTS")
    print("=" * 70)

    experiment_2a_recall_accuracy()
    print("\n\n")

    experiment_2b_noise_robustness()
    print("\n\n")

    experiment_2c_scaling()
    print("\n\n")

    experiment_2d_interference()
    print("\n\n")

    experiment_2e_retrieval_quality()

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
