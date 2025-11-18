"""
DRAI Resonance Layer - The "Second Brain"

This module implements the main resonance cortex that can be grafted onto
transformer attention heads. It maintains persistent memory through attractors
and generates synthetic K/V pairs for attention mixing.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from .attractor import AttractorField


class DraiResonanceLayer(nn.Module):
    """
    Dynamic Resonance AI Layer for transformer integration.

    This layer processes query vectors through an attractor field and generates
    synthetic key/value pairs that represent persistent memory. It can be
    injected into a transformer's attention mechanism.

    The layer:
    1. Receives query vectors from attention heads
    2. Checks for matches in the attractor field
    3. Strengthens matched attractors or creates new ones
    4. Generates synthetic K/V pairs for attention mixing

    Parameters:
        hidden_size: Model hidden dimension
        num_heads: Number of attention heads (for compatibility)
        head_dim: Dimension per head (usually hidden_size // num_heads)
        max_attractors: Maximum attractors to maintain (default: 64)
        theta_match: Similarity threshold for matches (default: 0.85)
        alpha: Strength boost on match (default: 0.1)
        lambda_decay: Strength decay rate (default: 0.95)
        S_init: Initial strength for new attractors (default: 1.0)
        S_min: Minimum strength threshold (default: 0.1)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 1,
        head_dim: Optional[int] = None,
        max_attractors: int = 64,
        theta_match: float = 0.85,
        alpha: float = 0.1,
        lambda_decay: float = 0.95,
        S_init: float = 1.0,
        S_min: float = 0.1,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_heads

        # Attractor field
        self.attractor_field = AttractorField(
            head_dim=self.head_dim,
            max_attractors=max_attractors,
            theta_match=theta_match,
            alpha=alpha,
            lambda_decay=lambda_decay,
            S_init=S_init,
            S_min=S_min,
        )

        # Projection layers for synthetic K/V generation
        # These learn to transform attractor vectors into appropriate K/V representations
        self.key_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.value_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)

        # Initialize projections to identity-like (start conservative)
        nn.init.eye_(self.key_projection.weight)
        nn.init.eye_(self.value_projection.weight)

    def forward(
        self,
        query_layer: torch.Tensor,
        apply_decay: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process query vectors and generate synthetic K/V pairs.

        Args:
            query_layer: Query tensor [seq_len, batch, num_heads, head_dim]
                        or [seq_len, batch, head_dim] for single head
            apply_decay: Whether to apply attractor decay (default: True)

        Returns:
            k_reson: Synthetic key tensor [seq_len, batch, 1, head_dim]
            v_reson: Synthetic value tensor [seq_len, batch, 1, head_dim]

        Note: Returns one synthetic head regardless of input num_heads.
              This synthetic head is concatenated with existing heads.
        """
        # Handle different input shapes
        if query_layer.dim() == 3:
            # [seq_len, batch, head_dim]
            seq_len, batch, _ = query_layer.shape
            queries = query_layer  # [seq_len, batch, head_dim]
        elif query_layer.dim() == 4:
            # [seq_len, batch, num_heads, head_dim]
            # Use first head as representative
            seq_len, batch, _, _ = query_layer.shape
            queries = query_layer[:, :, 0, :]  # [seq_len, batch, head_dim]
        else:
            raise ValueError(f"Unexpected query shape: {query_layer.shape}")

        # Process each position in the sequence
        # For simplicity, we'll use the mean query vector across sequence
        # (In practice, you might want per-token processing)
        mean_query = queries.mean(dim=0).mean(dim=0)  # [head_dim]

        # Query the attractor field
        attractor_vector, is_match = self.attractor_field(
            mean_query,
            apply_decay=apply_decay
        )

        if is_match:
            # Use the matched attractor
            resonance_vector = attractor_vector
        else:
            # Novel pattern - decide whether to add it
            # For now, always add if there's room
            added = self.attractor_field.add_attractor(mean_query)
            if added:
                resonance_vector = mean_query
            else:
                # Field full - use mean query anyway or return zeros
                resonance_vector = mean_query

        # Generate synthetic K/V from resonance vector
        # Shape: [head_dim] -> [head_dim]
        k_synthetic = self.key_projection(resonance_vector)
        v_synthetic = self.value_projection(resonance_vector)

        # Expand to match expected output shape: [seq_len, batch, 1, head_dim]
        k_reson = k_synthetic.view(1, 1, 1, self.head_dim).expand(
            seq_len, batch, 1, self.head_dim
        )
        v_reson = v_synthetic.view(1, 1, 1, self.head_dim).expand(
            seq_len, batch, 1, self.head_dim
        )

        return k_reson, v_reson

    def get_attractor_state(self) -> dict:
        """Get current attractor field state for inspection."""
        return self.attractor_field.get_state()

    def reset_attractors(self):
        """Clear all attractors (useful for testing/experimentation)."""
        self.attractor_field.reset()


# For backwards compatibility if needed
class DraiResonanceHead(DraiResonanceLayer):
    """Alias for DraiResonanceLayer."""
    pass
