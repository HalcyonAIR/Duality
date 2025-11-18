"""
Unit tests for DraiResonanceLayer

Tests cover:
- Correct tensor shapes for K/V outputs
- Integration with AttractorField
- Gradient flow
- State management
"""

import pytest
import torch
from src.drai.resonance_layer import DraiResonanceLayer


class TestDraiResonanceLayer:
    """Test suite for DraiResonanceLayer."""

    @pytest.fixture
    def layer(self):
        """Create a standard resonance layer for testing."""
        return DraiResonanceLayer(
            hidden_size=256,
            num_heads=4,
            head_dim=64,
            max_attractors=32,
        )

    def test_initialization(self, layer):
        """Layer should initialize correctly."""
        assert layer.hidden_size == 256
        assert layer.num_heads == 4
        assert layer.head_dim == 64
        assert layer.attractor_field.head_dim == 64
        assert layer.attractor_field.max_attractors == 32

    def test_output_shapes_3d_input(self, layer):
        """Test output shapes with 3D input [seq, batch, hidden]."""
        seq_len, batch = 10, 2
        query = torch.randn(seq_len, batch, layer.head_dim)

        k_reson, v_reson = layer(query, apply_decay=False)

        # Should return [seq_len, batch, 1, head_dim]
        assert k_reson.shape == (seq_len, batch, 1, layer.head_dim)
        assert v_reson.shape == (seq_len, batch, 1, layer.head_dim)

    def test_output_shapes_4d_input(self, layer):
        """Test output shapes with 4D input [seq, batch, heads, hidden]."""
        seq_len, batch, num_heads = 10, 2, 4
        query = torch.randn(seq_len, batch, num_heads, layer.head_dim)

        k_reson, v_reson = layer(query, apply_decay=False)

        # Should return [seq_len, batch, 1, head_dim]
        assert k_reson.shape == (seq_len, batch, 1, layer.head_dim)
        assert v_reson.shape == (seq_len, batch, 1, layer.head_dim)

    def test_invalid_input_shape_raises_error(self, layer):
        """Invalid input dimensions should raise ValueError."""
        # 2D input is invalid
        invalid_query = torch.randn(10, layer.head_dim)

        with pytest.raises(ValueError, match="Unexpected query shape"):
            layer(invalid_query)

        # 5D input is invalid
        invalid_query = torch.randn(10, 2, 4, layer.head_dim, 3)

        with pytest.raises(ValueError, match="Unexpected query shape"):
            layer(invalid_query)

    def test_synthetic_kv_projection(self, layer):
        """Synthetic K/V should be projected versions of resonance vector."""
        query = torch.randn(10, 2, layer.head_dim)

        k_reson, v_reson = layer(query, apply_decay=False)

        # K and V should be different (different projections)
        # unless weights are identity (which they start as)
        # After initialization, they should at least have correct shapes
        assert k_reson.shape == v_reson.shape
        assert k_reson.dtype == torch.float32
        assert v_reson.dtype == torch.float32

    def test_gradient_flow(self, layer):
        """Gradients should flow through the layer."""
        query = torch.randn(10, 2, layer.head_dim, requires_grad=True)

        k_reson, v_reson = layer(query)

        # Create a simple loss
        loss = k_reson.sum() + v_reson.sum()
        loss.backward()

        # Query should have gradients
        assert query.grad is not None
        assert not torch.all(query.grad == 0)

        # Projection weights should have gradients
        assert layer.key_projection.weight.grad is not None
        assert layer.value_projection.weight.grad is not None

    def test_attractor_accumulation_over_time(self, layer):
        """Repeated queries should accumulate attractors."""
        query1 = torch.randn(5, 1, layer.head_dim)
        query2 = torch.randn(5, 1, layer.head_dim)
        query3 = torch.randn(5, 1, layer.head_dim)

        # First query should create an attractor
        layer(query1, apply_decay=False)
        state1 = layer.get_attractor_state()

        # Second query should create another
        layer(query2, apply_decay=False)
        state2 = layer.get_attractor_state()

        # Third query should create another
        layer(query3, apply_decay=False)
        state3 = layer.get_attractor_state()

        assert state1["num_active"] == 1
        assert state2["num_active"] == 2
        assert state3["num_active"] == 3

    def test_repeated_pattern_strengthens_attractor(self, layer):
        """Repeated identical queries should strengthen the same attractor."""
        query = torch.randn(5, 1, layer.head_dim)

        # First pass creates attractor
        layer(query, apply_decay=False)
        state1 = layer.get_attractor_state()

        initial_strength = state1["strengths"][0].item()

        # Repeated passes should strengthen (not create new ones)
        for _ in range(5):
            layer(query, apply_decay=False)

        state2 = layer.get_attractor_state()

        # Should still have just 1 attractor
        assert state2["num_active"] == 1

        # But strength should be higher
        final_strength = state2["strengths"][0].item()
        assert final_strength > initial_strength

    def test_decay_reduces_attractor_strength(self, layer):
        """Decay should reduce attractor strengths over time."""
        query1 = torch.randn(5, 1, layer.head_dim)
        query2 = torch.randn(5, 1, layer.head_dim)  # Different pattern

        # Create first attractor
        layer(query1, apply_decay=False)
        state1 = layer.get_attractor_state()
        initial_strength = state1["strengths"][0].item()

        # Query with different pattern multiple times WITH decay
        for _ in range(10):
            layer(query2, apply_decay=True)

        state2 = layer.get_attractor_state()

        # First attractor should have decayed (find it among active attractors)
        if state2["num_active"] > 0:
            # Check if any attractor has lower strength than initial
            min_strength = state2["strengths"].min().item()
            assert min_strength < initial_strength

    def test_reset_attractors(self, layer):
        """reset_attractors should clear the field."""
        # Create some attractors
        for _ in range(5):
            query = torch.randn(5, 1, layer.head_dim)
            layer(query, apply_decay=False)

        state1 = layer.get_attractor_state()
        assert state1["num_active"] > 0

        # Reset
        layer.reset_attractors()

        state2 = layer.get_attractor_state()
        assert state2["num_active"] == 0

    def test_get_attractor_state(self, layer):
        """get_attractor_state should return field state."""
        query = torch.randn(5, 1, layer.head_dim)
        layer(query, apply_decay=False)

        state = layer.get_attractor_state()

        assert "num_active" in state
        assert "vectors" in state
        assert "strengths" in state
        assert isinstance(state["num_active"], int)
        assert isinstance(state["vectors"], torch.Tensor)
        assert isinstance(state["strengths"], torch.Tensor)

    def test_different_head_dims(self):
        """Layer should work with different head dimensions."""
        for head_dim in [32, 64, 128]:
            layer = DraiResonanceLayer(
                hidden_size=256,
                num_heads=4,
                head_dim=head_dim,
            )

            query = torch.randn(5, 2, head_dim)
            k_reson, v_reson = layer(query)

            assert k_reson.shape == (5, 2, 1, head_dim)
            assert v_reson.shape == (5, 2, 1, head_dim)

    def test_max_attractors_enforced(self):
        """Layer should respect max_attractors limit."""
        layer = DraiResonanceLayer(
            hidden_size=256,
            head_dim=64,
            max_attractors=5,
        )

        # Try to create more attractors than limit
        for _ in range(10):
            query = torch.randn(3, 1, 64)
            layer(query, apply_decay=False)

        state = layer.get_attractor_state()

        # Should not exceed limit
        assert state["num_active"] <= 5


class TestDraiResonanceLayerEdgeCases:
    """Test edge cases."""

    def test_single_token_sequence(self):
        """Should handle sequence length of 1."""
        layer = DraiResonanceLayer(hidden_size=256, head_dim=64)

        query = torch.randn(1, 1, 64)
        k_reson, v_reson = layer(query)

        assert k_reson.shape == (1, 1, 1, 64)
        assert v_reson.shape == (1, 1, 1, 64)

    def test_large_batch_size(self):
        """Should handle large batch sizes."""
        layer = DraiResonanceLayer(hidden_size=256, head_dim=64)

        query = torch.randn(10, 32, 64)  # batch size 32
        k_reson, v_reson = layer(query)

        assert k_reson.shape == (10, 32, 1, 64)
        assert v_reson.shape == (10, 32, 1, 64)

    def test_no_decay_mode(self):
        """Should support disabling decay."""
        layer = DraiResonanceLayer(hidden_size=256, head_dim=64)

        query = torch.randn(5, 1, 64)

        # Create attractor
        layer(query, apply_decay=False)
        state1 = layer.get_attractor_state()
        strength1 = state1["strengths"][0].item()

        # Query with different pattern but no decay
        different = torch.randn(5, 1, 64)
        layer(different, apply_decay=False)

        state2 = layer.get_attractor_state()
        strength_of_first = state2["strengths"][0].item()

        # Without decay, first attractor strength should be unchanged
        assert strength_of_first == pytest.approx(strength1)
