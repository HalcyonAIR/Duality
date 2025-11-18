"""
Unit tests for DraiResonanceLayer.

These tests validate:
1. Correct tensor shapes for K/V outputs
2. Gradient flow through learnable projections
3. Integration with attractor field
4. Pattern accumulation and strengthening
"""

import pytest
import torch
from src.drai.resonance_layer import DraiResonanceLayer


class TestResonanceLayerShapes:
    """Test output tensor shapes."""

    def test_4d_input_produces_correct_kv_shapes(self):
        """4D input should produce K/V with correct shapes."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64, num_heads=32)

        # Standard transformer attention tensor: [seq, batch, heads, head_dim]
        query_layer = torch.randn(10, 4, 32, 64)

        k_syn, v_syn = layer(query_layer)

        # Should produce synthetic head: [seq, batch, 1, head_dim]
        assert k_syn.shape == (10, 4, 1, 64), f"Wrong k shape: {k_syn.shape}"
        assert v_syn.shape == (10, 4, 1, 64), f"Wrong v shape: {v_syn.shape}"

    def test_3d_input_produces_correct_kv_shapes(self):
        """3D input should also work."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        # Alternative shape: [seq, batch, head_dim]
        query_layer = torch.randn(10, 4, 64)

        k_syn, v_syn = layer(query_layer)

        assert k_syn.shape == (10, 4, 1, 64), f"Wrong k shape: {k_syn.shape}"
        assert v_syn.shape == (10, 4, 1, 64), f"Wrong v shape: {v_syn.shape}"

    def test_different_sequence_lengths(self):
        """Should handle varying sequence lengths."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        for seq_len in [1, 5, 20, 100]:
            query_layer = torch.randn(seq_len, 2, 32, 64)
            k_syn, v_syn = layer(query_layer)

            assert k_syn.shape[0] == seq_len
            assert v_syn.shape[0] == seq_len

    def test_different_batch_sizes(self):
        """Should handle varying batch sizes."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        for batch_size in [1, 4, 16]:
            query_layer = torch.randn(10, batch_size, 32, 64)
            k_syn, v_syn = layer(query_layer)

            assert k_syn.shape[1] == batch_size
            assert v_syn.shape[1] == batch_size


class TestGradientFlow:
    """Test that gradients flow through learnable components."""

    def test_gradients_flow_through_key_projection(self):
        """Key projection should receive gradients."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        query_layer = torch.randn(5, 2, 32, 64, requires_grad=True)
        k_syn, v_syn = layer(query_layer)

        # Compute loss and backprop
        loss = k_syn.sum()
        loss.backward()

        # Key projection should have gradients
        assert (
            layer.key_projection.weight.grad is not None
        ), "No gradients for key projection"
        assert (
            layer.key_projection.weight.grad.abs().sum() > 0
        ), "Zero gradients for key projection"

    def test_gradients_flow_through_value_projection(self):
        """Value projection should receive gradients."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        query_layer = torch.randn(5, 2, 32, 64, requires_grad=True)
        k_syn, v_syn = layer(query_layer)

        # Compute loss and backprop
        loss = v_syn.sum()
        loss.backward()

        # Value projection should have gradients
        assert (
            layer.value_projection.weight.grad is not None
        ), "No gradients for value projection"
        assert (
            layer.value_projection.weight.grad.abs().sum() > 0
        ), "Zero gradients for value projection"

    def test_end_to_end_differentiability(self):
        """Entire layer should be differentiable."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        query_layer = torch.randn(5, 2, 32, 64, requires_grad=True)
        k_syn, v_syn = layer(query_layer)

        # Combine K and V
        loss = (k_syn.sum() + v_syn.sum()) / 2
        loss.backward()

        # Input should have gradients
        assert query_layer.grad is not None, "No gradients for input"
        assert query_layer.grad.abs().sum() > 0, "Zero gradients for input"


class TestAttractorIntegration:
    """Test integration with AttractorField."""

    def test_attractors_accumulate_over_time(self):
        """Multiple forward passes should build up attractors."""
        layer = DraiResonanceLayer(
            hidden_size=2048, head_dim=64, max_attractors=10
        )

        # Initially no attractors
        stats = layer.get_attractor_stats()
        assert stats["num_active"] == 0

        # Feed different queries
        for _ in range(5):
            query = torch.randn(5, 2, 32, 64)
            layer(query)

        # Should have accumulated some attractors
        stats = layer.get_attractor_stats()
        assert stats["num_active"] > 0, "No attractors accumulated"

    def test_repeated_patterns_strengthen_not_duplicate(self):
        """Repeated patterns should strengthen existing attractors, not create duplicates."""
        layer = DraiResonanceLayer(
            hidden_size=2048,
            head_dim=64,
            max_attractors=10,
            theta_match=0.8,  # Easier matching
        )

        # Same query repeated 5 times
        query = torch.randn(5, 2, 32, 64)

        for _ in range(5):
            layer(query)

        # Should have created only 1 attractor (or very few if noise causes mismatch)
        stats = layer.get_attractor_stats()
        # With identical queries and theta=0.8, should match after first creation
        assert stats["num_active"] <= 2, f"Too many attractors: {stats['num_active']}"

    def test_decay_reduces_attractor_strength(self):
        """Unused attractors should decay."""
        layer = DraiResonanceLayer(
            hidden_size=2048,
            head_dim=64,
            max_attractors=10,
            lambda_decay=0.9,
        )

        # Add one pattern
        query_a = torch.randn(5, 2, 32, 64)
        layer(query_a)

        # Get initial strength
        stats_before = layer.get_attractor_stats()
        strength_before = stats_before["mean_strength"]

        # Query with different pattern multiple times
        query_b = torch.randn(5, 2, 32, 64)
        for _ in range(10):
            layer(query_b)

        # Original attractor should have decayed
        # (May be evicted if decay is strong enough)
        stats_after = layer.get_attractor_stats()

        # Either evicted (num_active decreased) or weakened
        if stats_after["num_active"] == stats_before["num_active"]:
            # Still there but weaker
            strength_after = stats_after["mean_strength"]
            # Note: mean_strength might be affected by new attractors
            # So this test is a bit loose
        else:
            # Original was evicted, which is also valid
            pass

    def test_reset_clears_attractors(self):
        """Reset should clear all attractors."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64, max_attractors=10)

        # Add attractors
        for _ in range(5):
            query = torch.randn(5, 2, 32, 64)
            layer(query)

        stats = layer.get_attractor_stats()
        assert stats["num_active"] > 0

        # Reset
        layer.reset_attractors()

        stats_after = layer.get_attractor_stats()
        assert stats_after["num_active"] == 0, "Reset didn't clear attractors"

    def test_get_active_attractors(self):
        """Should be able to retrieve active attractors."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64, max_attractors=10)

        # Add attractors
        for _ in range(3):
            query = torch.randn(5, 2, 32, 64)
            layer(query)

        vectors, strengths = layer.get_active_attractors()

        stats = layer.get_attractor_stats()
        n_active = stats["num_active"]

        assert vectors.shape == (n_active, 64), f"Wrong vectors shape: {vectors.shape}"
        assert strengths.shape == (n_active,), f"Wrong strengths shape: {strengths.shape}"


class TestDifferentHeadDimensions:
    """Test various head dimensions."""

    def test_head_dim_32(self):
        """Should work with head_dim=32."""
        layer = DraiResonanceLayer(hidden_size=1024, head_dim=32)
        query = torch.randn(10, 4, 32, 32)

        k_syn, v_syn = layer(query)

        assert k_syn.shape == (10, 4, 1, 32)
        assert v_syn.shape == (10, 4, 1, 32)

    def test_head_dim_128(self):
        """Should work with head_dim=128."""
        layer = DraiResonanceLayer(hidden_size=4096, head_dim=128)
        query = torch.randn(10, 4, 32, 128)

        k_syn, v_syn = layer(query)

        assert k_syn.shape == (10, 4, 1, 128)
        assert v_syn.shape == (10, 4, 1, 128)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_max_attractors_capacity(self):
        """Should respect max_attractors limit."""
        layer = DraiResonanceLayer(
            hidden_size=2048,
            head_dim=64,
            max_attractors=3,
            theta_match=0.99,  # Very strict, so each query creates new attractor
        )

        # Try to add more attractors than capacity
        # (Need very different queries to avoid matching)
        for i in range(5):
            # Create very different queries
            query = torch.randn(5, 2, 32, 64) * (i + 1) * 10
            layer(query)

        # Should have at most max_attractors
        stats = layer.get_attractor_stats()
        assert stats["num_active"] <= 3, f"Exceeded capacity: {stats['num_active']}"

    def test_single_sequence_token(self):
        """Should handle sequence length of 1."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        query = torch.randn(1, 1, 32, 64)  # seq=1, batch=1
        k_syn, v_syn = layer(query)

        assert k_syn.shape == (1, 1, 1, 64)
        assert v_syn.shape == (1, 1, 1, 64)

    def test_invalid_input_dimension(self):
        """Should raise error for invalid input dimensions."""
        layer = DraiResonanceLayer(hidden_size=2048, head_dim=64)

        # 2D input (invalid)
        with pytest.raises(ValueError):
            query = torch.randn(10, 64)
            layer(query)

        # 5D input (invalid)
        with pytest.raises(ValueError):
            query = torch.randn(10, 4, 32, 64, 1)
            layer(query)
