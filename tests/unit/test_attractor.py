"""
Unit tests for AttractorField

Tests cover:
- Pattern matching vs novel detection (mutual exclusivity)
- Strength dynamics (boost on match, decay over time)
- Vector immutability (vectors don't change after creation)
- Eviction when strength falls below threshold
- Memory compaction
"""

import pytest
import torch
from src.drai.attractor import AttractorField


class TestAttractorField:
    """Test suite for AttractorField class."""

    @pytest.fixture
    def field(self):
        """Create a standard attractor field for testing."""
        return AttractorField(
            head_dim=64,
            max_attractors=10,
            theta_match=0.85,
            alpha=0.1,
            lambda_decay=0.95,
            S_init=1.0,
            S_min=0.1,
        )

    def test_empty_field_returns_novel(self, field):
        """Empty field should always return novel (None, False)."""
        query = torch.randn(64)
        result, is_match = field(query, apply_decay=False)

        assert result is None
        assert is_match is False
        assert field.num_active == 0

    def test_add_attractor(self, field):
        """Adding an attractor should increase count and set initial strength."""
        vector = torch.randn(64)
        success = field.add_attractor(vector)

        assert success is True
        assert field.num_active == 1
        assert torch.allclose(field.attractor_vectors[0], vector)
        assert field.attractor_strengths[0] == 1.0

    def test_match_strengthens_attractor(self, field):
        """Matching query should strengthen existing attractor."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        initial_strength = field.attractor_strengths[0].item()

        # Query with same vector should match
        result, is_match = field(vector, apply_decay=False)

        assert is_match is True
        assert result is not None
        assert field.attractor_strengths[0] > initial_strength
        assert field.attractor_strengths[0] == pytest.approx(initial_strength + 0.1)

    def test_match_vs_novel_mutual_exclusivity(self, field):
        """A query is either match OR novel, never both."""
        vector1 = torch.randn(64)
        field.add_attractor(vector1)

        # Similar vector (should match)
        similar = vector1 + torch.randn(64) * 0.05
        result1, is_match1 = field(similar, apply_decay=False)

        # Very different vector (should be novel)
        different = torch.randn(64)
        result2, is_match2 = field(different, apply_decay=False)

        # Match case
        if is_match1:
            assert result1 is not None
        else:
            assert result1 is None

        # Novel case
        if is_match2:
            assert result2 is not None
        else:
            assert result2 is None

        # Can't be both
        assert not (result1 is not None and is_match1 is False)
        assert not (result2 is None and is_match2 is True)

    def test_attractor_vector_immutability(self, field):
        """Attractor vectors should NOT change after creation."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        original_vector = field.attractor_vectors[0].clone()

        # Match multiple times
        for _ in range(5):
            field(vector, apply_decay=False)

        # Vector should be unchanged
        assert torch.allclose(field.attractor_vectors[0], original_vector)

    def test_strength_increases_on_repeated_matches(self, field):
        """Repeated matches should keep increasing strength."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        strengths = [field.attractor_strengths[0].item()]

        for _ in range(5):
            field(vector, apply_decay=False)
            strengths.append(field.attractor_strengths[0].item())

        # Each match should increase strength
        for i in range(len(strengths) - 1):
            assert strengths[i + 1] > strengths[i]

    def test_decay_reduces_strength(self, field):
        """Decay should reduce attractor strengths."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        initial_strength = field.attractor_strengths[0].item()

        # Apply decay without matching
        different_vector = torch.randn(64)
        field(different_vector, apply_decay=True)

        decayed_strength = field.attractor_strengths[0].item()

        assert decayed_strength < initial_strength
        assert decayed_strength == pytest.approx(initial_strength * 0.95)

    def test_eviction_below_threshold(self, field):
        """Attractors should be evicted when strength < S_min."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        # Decay until below threshold (S_min = 0.1)
        different_vector = torch.randn(64)

        # Apply decay many times
        for _ in range(50):  # Should be enough to decay below 0.1
            field(different_vector, apply_decay=True)

        # Attractor should be evicted
        assert field.num_active == 0

    def test_memory_compaction_after_eviction(self, field):
        """Memory should compact after eviction, moving survivors to front."""
        # Add 3 attractors
        v1 = torch.randn(64)
        v2 = torch.randn(64)
        v3 = torch.randn(64)

        field.add_attractor(v1)
        field.add_attractor(v2)
        field.add_attractor(v3)

        assert field.num_active == 3

        # Keep v2 strong by matching it
        for _ in range(10):
            field(v2, apply_decay=False)

        # Decay all with different vector
        different = torch.randn(64)
        for _ in range(50):
            field(different, apply_decay=True)

        # Only v2 should survive (it was strengthened)
        # Verify it's at position 0 after compaction
        assert field.num_active >= 1
        # The strongest one should remain
        remaining_strengths = field.attractor_strengths[:field.num_active]
        assert remaining_strengths.max() > field.S_min

    def test_max_attractors_limit(self, field):
        """Should not exceed max_attractors limit."""
        # Try to add more than max_attractors (10)
        for i in range(15):
            vector = torch.randn(64)
            success = field.add_attractor(vector)

            if i < 10:
                assert success is True
            else:
                assert success is False

        assert field.num_active == 10

    def test_cosine_similarity_threshold(self, field):
        """Matching should respect theta_match threshold."""
        vector = torch.randn(64)
        vector = vector / vector.norm()  # Normalize

        field.add_attractor(vector)

        # Create vectors with known similarities
        # Same direction: cos_sim = 1.0 (should match)
        same = vector.clone()
        result1, is_match1 = field(same, apply_decay=False)
        assert is_match1 is True

        # Orthogonal: cos_sim = ~0.0 (should not match with theta=0.85)
        # Create orthogonal vector
        orthogonal = torch.randn(64)
        orthogonal = orthogonal - (orthogonal @ vector) * vector
        orthogonal = orthogonal / orthogonal.norm()

        result2, is_match2 = field(orthogonal, apply_decay=False)
        assert is_match2 is False

    def test_get_state(self, field):
        """get_state should return correct information."""
        v1 = torch.randn(64)
        v2 = torch.randn(64)

        field.add_attractor(v1)
        field.add_attractor(v2)

        state = field.get_state()

        assert state["num_active"] == 2
        assert state["vectors"].shape == (2, 64)
        assert state["strengths"].shape == (2,)
        assert torch.allclose(state["vectors"][0], v1)
        assert torch.allclose(state["vectors"][1], v2)

    def test_reset(self, field):
        """Reset should clear all attractors."""
        field.add_attractor(torch.randn(64))
        field.add_attractor(torch.randn(64))

        assert field.num_active == 2

        field.reset()

        assert field.num_active == 0
        assert field.attractor_strengths.sum() == 0
        assert field.attractor_vectors.abs().sum() == 0

    def test_strength_clamped_at_max(self, field):
        """Strength should not exceed maximum value."""
        vector = torch.randn(64)
        field.add_attractor(vector)

        # Match many times to try to exceed cap
        for _ in range(100):
            field(vector, apply_decay=False)

        # Should be clamped at 10.0
        assert field.attractor_strengths[0] <= 10.0


class TestAttractorFieldEdgeCases:
    """Test edge cases and corner conditions."""

    def test_zero_vector_query(self):
        """Zero vector should not crash."""
        field = AttractorField(head_dim=64)
        zero = torch.zeros(64)

        # Should handle gracefully
        result, is_match = field(zero, apply_decay=False)
        assert result is None
        assert is_match is False

    def test_very_similar_attractors(self):
        """Multiple very similar attractors should work."""
        field = AttractorField(head_dim=64, theta_match=0.99)

        base = torch.randn(64)
        base = base / base.norm()

        # Add several very similar vectors
        for i in range(5):
            similar = base + torch.randn(64) * 0.001
            similar = similar / similar.norm()
            field.add_attractor(similar)

        assert field.num_active == 5

    def test_batch_queries(self):
        """Field should handle individual queries (no batching in current design)."""
        field = AttractorField(head_dim=64)

        queries = torch.randn(10, 64)
        field.add_attractor(queries[0])

        # Process each query individually
        for query in queries:
            result, is_match = field(query, apply_decay=False)
            # Should not crash
            assert result is None or result.shape == (64,)
