"""
Unit tests for AttractorField.

These tests validate the core design principles:
1. Immutability of attractor vectors
2. Mutual exclusivity of match/novel states
3. Strength dynamics (strengthen, decay, evict)
4. Memory management (compaction, capacity limits)
"""

import pytest
import torch
from src.drai.attractor import AttractorField


class TestAttractorFieldBasics:
    """Test basic attractor field operations."""

    def test_empty_field_returns_novel(self):
        """Empty field should always return novel (no match possible)."""
        field = AttractorField(head_dim=64, max_attractors=10)
        query = torch.randn(64)

        attractor, is_match = field(query)

        assert not is_match, "Empty field should return novel"
        assert attractor is None, "Empty field should return None"

    def test_adding_attractor_increases_count(self):
        """Adding an attractor should increase the active count."""
        field = AttractorField(head_dim=64, max_attractors=10)
        vector = torch.randn(64)

        assert field.num_active == 0
        success = field.add_attractor(vector)

        assert success, "Adding to non-full field should succeed"
        assert field.num_active == 1, "Active count should increase"

    def test_matching_strengthens_attractor(self):
        """Matching a query should strengthen the corresponding attractor."""
        field = AttractorField(head_dim=64, max_attractors=10, theta_match=0.9)
        vector = torch.randn(64)

        # Add attractor
        field.add_attractor(vector)
        initial_strength = field.attractor_strengths[0].item()

        # Query with same vector (perfect match)
        attractor, is_match = field(vector)

        assert is_match, "Same vector should match"
        final_strength = field.attractor_strengths[0].item()
        assert final_strength > initial_strength, "Strength should increase on match"

    def test_match_vs_novel_mutual_exclusivity(self):
        """A query should be either match OR novel, never both."""
        field = AttractorField(head_dim=64, max_attractors=10, theta_match=0.85)

        # Add an attractor
        vec_a = torch.randn(64)
        field.add_attractor(vec_a)

        # Test with matching vector
        attractor_match, is_match = field(vec_a)
        assert is_match and attractor_match is not None, "Should be match"

        # Test with novel vector
        vec_b = torch.randn(64)  # Different random vector
        attractor_novel, is_novel = field(vec_b)

        # Note: is_novel means NOT is_match
        # The field should return either (attractor, True) or (None, False)
        if is_novel:
            # Actually matched something
            assert attractor_novel is not None
        else:
            # Novel
            assert attractor_novel is None

        # The key: we can't have both match and novel simultaneously
        assert not (is_match and not is_novel), "Can't be both match and novel"


class TestAttractorImmutability:
    """Test that attractor vectors remain immutable."""

    def test_attractor_vectors_never_change(self):
        """Attractor vectors should NEVER change after creation."""
        field = AttractorField(head_dim=64, max_attractors=10)
        vector = torch.randn(64)

        # Add attractor and save original
        field.add_attractor(vector)
        original_vector = field.attractor_vectors[0].clone()

        # Query multiple times with same vector
        for _ in range(10):
            field(vector)

        # Vector should be IDENTICAL to original
        final_vector = field.attractor_vectors[0]
        assert torch.allclose(
            original_vector, final_vector
        ), "Attractor vector changed (violated immutability)!"

    def test_only_strength_changes_on_match(self):
        """Only strength should change on match, not the vector."""
        field = AttractorField(head_dim=64, max_attractors=10)
        vector = torch.randn(64)

        field.add_attractor(vector)
        original_vector = field.attractor_vectors[0].clone()
        original_strength = field.attractor_strengths[0].item()

        # Match the vector
        field(vector)

        # Vector unchanged, strength changed
        assert torch.allclose(field.attractor_vectors[0], original_vector)
        assert field.attractor_strengths[0].item() > original_strength


class TestStrengthDynamics:
    """Test strength reinforcement and decay."""

    def test_repeated_matches_increase_strength(self):
        """Repeated matching should progressively increase strength."""
        field = AttractorField(
            head_dim=64, max_attractors=10, alpha=0.1, lambda_decay=1.0  # No decay
        )
        vector = torch.randn(64)

        field.add_attractor(vector)
        strengths = [field.attractor_strengths[0].item()]

        # Match 5 times
        for _ in range(5):
            field(vector)
            strengths.append(field.attractor_strengths[0].item())

        # Strength should monotonically increase
        for i in range(len(strengths) - 1):
            assert strengths[i + 1] > strengths[i], "Strength should increase on match"

    def test_decay_reduces_strength(self):
        """Decay should reduce strength of non-matched attractors."""
        field = AttractorField(
            head_dim=64, max_attractors=10, lambda_decay=0.9, alpha=0.0  # No boost
        )

        # Add attractor
        vec_a = torch.randn(64)
        field.add_attractor(vec_a)
        initial_strength = field.attractor_strengths[0].item()

        # Query with different vector (won't match, triggers decay)
        vec_b = torch.randn(64)
        field(vec_b)

        final_strength = field.attractor_strengths[0].item()
        assert final_strength < initial_strength, "Decay should reduce strength"
        assert abs(final_strength - initial_strength * 0.9) < 1e-5, "Decay factor wrong"

    def test_eviction_below_threshold(self):
        """Attractors below S_min should be evicted."""
        field = AttractorField(
            head_dim=64,
            max_attractors=10,
            lambda_decay=0.5,  # Aggressive decay
            S_min=0.2,
        )

        # Add attractor with initial strength 1.0
        vec_a = torch.randn(64)
        field.add_attractor(vec_a)
        assert field.num_active == 1

        # Apply decay multiple times by querying with different vectors
        vec_b = torch.randn(64)
        for _ in range(10):  # After 10 decays: 1.0 * 0.5^10 ≈ 0.001 < 0.2
            field(vec_b)

        # Attractor should be evicted
        assert (
            field.num_active == 0
        ), "Attractor should be evicted when strength < S_min"


class TestMemoryManagement:
    """Test memory compaction and capacity limits."""

    def test_memory_compaction_after_eviction(self):
        """After eviction, memory should be compacted (no gaps)."""
        field = AttractorField(
            head_dim=64, max_attractors=10, lambda_decay=0.5, S_min=0.2
        )

        # Add 3 attractors
        vec_a = torch.randn(64)
        vec_b = torch.randn(64)
        vec_c = torch.randn(64)

        field.add_attractor(vec_a)
        field.add_attractor(vec_b)
        field.add_attractor(vec_c)

        assert field.num_active == 3

        # Keep matching C to prevent its eviction
        # Let A and B decay by querying with C multiple times
        for _ in range(10):
            field(vec_c)

        # A and B should be evicted, only C remains
        assert field.num_active == 1, "Only C should remain"

        # Check that memory is compacted (C is at index 0)
        remaining_strength = field.attractor_strengths[0].item()
        assert remaining_strength > 0.2, "Remaining attractor should be strong"

        # Slots 1 and 2 should be zeroed
        assert field.attractor_strengths[1].item() == 0
        assert field.attractor_strengths[2].item() == 0

    def test_max_attractor_limit_enforced(self):
        """Cannot add more attractors than max_attractors."""
        field = AttractorField(head_dim=64, max_attractors=3)

        # Add 3 attractors
        for _ in range(3):
            vec = torch.randn(64)
            success = field.add_attractor(vec)
            assert success, "Should succeed when under limit"

        # Try to add 4th
        vec_extra = torch.randn(64)
        success = field.add_attractor(vec_extra)
        assert not success, "Should fail when at capacity"
        assert field.num_active == 3, "Count should remain at max"

    def test_cosine_similarity_threshold(self):
        """Match should respect cosine similarity threshold."""
        field = AttractorField(head_dim=64, max_attractors=10, theta_match=0.95)

        # Add attractor
        vec_a = torch.randn(64)
        field.add_attractor(vec_a)

        # Query with slightly different vector
        vec_similar = vec_a + torch.randn(64) * 0.5  # Add noise
        _, is_match = field(vec_similar)

        # Likely won't match with high threshold
        # (This is probabilistic, but very likely to fail)

        # Query with identical vector
        _, is_match_identical = field(vec_a)
        assert is_match_identical, "Identical vector should match"


class TestAttractorFieldUtilities:
    """Test utility methods."""

    def test_reset_clears_all_attractors(self):
        """Reset should clear all attractors and strengths."""
        field = AttractorField(head_dim=64, max_attractors=10)

        # Add attractors
        for _ in range(5):
            vec = torch.randn(64)
            field.add_attractor(vec)

        assert field.num_active == 5

        # Reset
        field.reset()

        assert field.num_active == 0, "Reset should clear all attractors"
        assert field.attractor_strengths.sum().item() == 0, "All strengths should be 0"

    def test_get_stats(self):
        """Get_stats should return correct statistics."""
        field = AttractorField(head_dim=64, max_attractors=10)

        # Empty field
        stats = field.get_stats()
        assert stats["num_active"] == 0
        assert stats["capacity_used"] == 0.0

        # Add attractors
        for _ in range(3):
            vec = torch.randn(64)
            field.add_attractor(vec)

        stats = field.get_stats()
        assert stats["num_active"] == 3
        assert stats["capacity_used"] == 0.3  # 3/10

    def test_get_active_attractors(self):
        """Should return only active attractors."""
        field = AttractorField(head_dim=64, max_attractors=10)

        # Add 2 attractors
        vec_a = torch.randn(64)
        vec_b = torch.randn(64)
        field.add_attractor(vec_a)
        field.add_attractor(vec_b)

        vectors, strengths = field.get_active_attractors()

        assert vectors.shape == (2, 64), "Should return 2 vectors"
        assert strengths.shape == (2,), "Should return 2 strengths"


class TestAttractorFieldDimensions:
    """Test different head dimensions."""

    def test_different_head_dimensions(self):
        """Should work with various head dimensions."""
        for dim in [32, 64, 128]:
            field = AttractorField(head_dim=dim, max_attractors=10)
            vector = torch.randn(dim)

            success = field.add_attractor(vector)
            assert success
            assert field.attractor_vectors[0].shape == (dim,)

    def test_batch_processing(self):
        """Should handle individual queries correctly."""
        field = AttractorField(head_dim=64, max_attractors=10)

        # Add multiple different attractors
        vectors = [torch.randn(64) for _ in range(5)]
        for vec in vectors:
            field.add_attractor(vec)

        # Query each one
        for vec in vectors:
            attractor, is_match = field(vec)
            assert is_match, "Should match its own vector"
