"""
DraiResonanceLayer - Integration layer for transformer attention.

This module provides the bridge between the AttractorField and transformer
attention mechanisms. It generates synthetic key/value pairs from attractor
states that can be concatenated with standard attention heads.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from .attractor import AttractorField
from .utils import create_identity_projection


class DraiResonanceLayer(nn.Module):
    """
    Resonance layer that generates synthetic K/V from attractor states.

    This layer serves as a "synthetic attention head" that represents
    pattern-based memory rather than token-based memory. It can be
    concatenated with standard attention heads, allowing the transformer's
    softmax to naturally arbitrate between token memory and pattern memory.

    Design Philosophy:
    - Minimal surgery: Acts as just another attention head
    - Natural arbitration: Softmax decides when to trust resonance
    - End-to-end differentiable: Gradients flow through projections
    - Learnable integration: K/V projections adapt during training

    Args:
        hidden_size: Total hidden size of the transformer
        head_dim: Dimension of each attention head
        num_heads: Number of standard attention heads (for reference)
        max_attractors: Maximum number of attractors to maintain
        theta_match: Similarity threshold for matching
        alpha: Strength increment on match
        lambda_decay: Decay factor per step
        S_init: Initial strength for new attractors
        S_min: Minimum strength before eviction
        device: Device to place tensors on
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: Optional[int] = None,
        max_attractors: int = 64,
        theta_match: float = 0.85,
        alpha: float = 0.1,
        lambda_decay: float = 0.95,
        S_init: float = 1.0,
        S_min: float = 0.1,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.device = device or torch.device("cpu")

        # The attractor field - the core memory substrate
        self.attractor_field = AttractorField(
            head_dim=head_dim,
            max_attractors=max_attractors,
            theta_match=theta_match,
            alpha=alpha,
            lambda_decay=lambda_decay,
            S_init=S_init,
            S_min=S_min,
            device=self.device,
        )

        # Learnable projections from attractor space to K/V space
        # Initialize as identity so initial behavior is minimal
        self.key_projection = create_identity_projection(head_dim, device=self.device)
        self.value_projection = create_identity_projection(
            head_dim, device=self.device
        )

    def forward(
        self, query_layer: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate synthetic key/value pair from resonance state.

        This method extracts a representative query, checks the attractor field,
        and produces a synthetic K/V pair that can be concatenated with standard
        attention heads.

        Args:
            query_layer: Query tensor from attention
                        Can be [seq, batch, num_heads, head_dim] (4D) or
                        [seq, batch, head_dim] (3D)

        Returns:
            Tuple of:
            - k_synthetic: Synthetic key [seq, batch, 1, head_dim]
            - v_synthetic: Synthetic value [seq, batch, 1, head_dim]
        """
        # Handle both 3D and 4D input shapes
        if query_layer.dim() == 4:
            # Standard shape: [seq, batch, num_heads, head_dim]
            seq_len, batch_size, num_heads, head_dim = query_layer.shape

            # Extract representative query by averaging across seq, batch, and heads
            # This gives us the "gist" of what the model is currently querying for
            representative_query = query_layer.mean(dim=0).mean(dim=0).mean(dim=0)
            # Shape: [head_dim]

        elif query_layer.dim() == 3:
            # Alternative shape: [seq, batch, head_dim]
            seq_len, batch_size, head_dim = query_layer.shape

            # Average across seq and batch
            representative_query = query_layer.mean(dim=0).mean(dim=0)
            # Shape: [head_dim]

        else:
            raise ValueError(
                f"Expected query_layer to be 3D or 4D, got {query_layer.dim()}D"
            )

        # Query the attractor field
        attractor_vector, is_match = self.attractor_field(representative_query)

        # If novel and field isn't full, add it
        if not is_match and attractor_vector is None:
            # Attempt to add new attractor
            added = self.attractor_field.add_attractor(representative_query)
            if added:
                # Use the newly added attractor
                resonance_vector = representative_query
            else:
                # Field is full, use a zero vector (no resonance contribution)
                resonance_vector = torch.zeros(
                    head_dim, device=self.device, dtype=query_layer.dtype
                )
        elif is_match:
            # Use the matched attractor
            resonance_vector = attractor_vector
        else:
            # Shouldn't happen, but handle gracefully
            resonance_vector = torch.zeros(
                head_dim, device=self.device, dtype=query_layer.dtype
            )

        # Project resonance vector into K/V space
        # This allows the model to learn how to transform attractors
        # into useful keys and values for attention
        k_projected = self.key_projection(resonance_vector)
        v_projected = self.value_projection(resonance_vector)

        # Expand to match input dimensions: [seq, batch, 1, head_dim]
        # The "1" represents a single synthetic head
        k_synthetic = k_projected.view(1, 1, 1, head_dim).expand(
            seq_len, batch_size, 1, head_dim
        )
        v_synthetic = v_projected.view(1, 1, 1, head_dim).expand(
            seq_len, batch_size, 1, head_dim
        )

        return k_synthetic, v_synthetic

    def get_attractor_stats(self) -> dict:
        """
        Get statistics about the current attractor field state.

        Returns:
            Dictionary with attractor field statistics
        """
        return self.attractor_field.get_stats()

    def reset_attractors(self) -> None:
        """
        Clear all attractors from the field.
        """
        self.attractor_field.reset()

    def get_active_attractors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get all currently active attractors.

        Returns:
            Tuple of (vectors, strengths)
        """
        return self.attractor_field.get_active_attractors()

    def __repr__(self) -> str:
        return (
            f"DraiResonanceLayer("
            f"head_dim={self.head_dim}, "
            f"attractor_field={self.attractor_field})"
        )
