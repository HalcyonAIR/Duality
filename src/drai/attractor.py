"""
Attractor Field - Pattern Detection and Memory Formation

This module implements the core attractor dynamics for DRAI:
- Detects recurring latent patterns
- Forms stable attractors with strength values
- Decays unused attractors over time
- Maintains mutual exclusivity between match and novel detection
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class AttractorField(nn.Module):
    """
    Manages a field of resonant attractors in latent space.

    Each attractor represents a stable pattern that has recurred over time.
    Attractors have:
    - vector: The latent representation (shape: [head_dim])
    - strength: Measure of stability/reinforcement (scalar)

    Parameters:
        head_dim: Dimensionality of latent vectors
        max_attractors: Maximum number of attractors to maintain
        theta_match: Cosine similarity threshold for pattern matching (default: 0.85)
        alpha: Strength boost when pattern matches (default: 0.1)
        lambda_decay: Strength decay rate per step (default: 0.95)
        S_init: Initial strength for new attractors (default: 1.0)
        S_min: Minimum strength threshold for eviction (default: 0.1)
    """

    def __init__(
        self,
        head_dim: int,
        max_attractors: int = 64,
        theta_match: float = 0.85,
        alpha: float = 0.1,
        lambda_decay: float = 0.95,
        S_init: float = 1.0,
        S_min: float = 0.1,
    ):
        super().__init__()

        self.head_dim = head_dim
        self.max_attractors = max_attractors
        self.theta_match = theta_match
        self.alpha = alpha
        self.lambda_decay = lambda_decay
        self.S_init = S_init
        self.S_min = S_min

        # Attractor storage (initialized empty)
        # Shape: [max_attractors, head_dim]
        self.register_buffer(
            "attractor_vectors",
            torch.zeros(max_attractors, head_dim)
        )
        # Shape: [max_attractors]
        self.register_buffer(
            "attractor_strengths",
            torch.zeros(max_attractors)
        )
        # Track number of active attractors
        self.register_buffer(
            "num_active",
            torch.tensor(0, dtype=torch.long)
        )

    def _cosine_similarity(self, query: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between query and a set of vectors.

        Args:
            query: [head_dim]
            vectors: [N, head_dim]

        Returns:
            similarities: [N]
        """
        query_norm = torch.nn.functional.normalize(query.unsqueeze(0), dim=-1)
        vectors_norm = torch.nn.functional.normalize(vectors, dim=-1)
        return (query_norm @ vectors_norm.T).squeeze(0)

    def forward(
        self,
        query: torch.Tensor,
        apply_decay: bool = True
    ) -> Tuple[Optional[torch.Tensor], bool]:
        """
        Process a query vector through the attractor field.

        Returns the best matching attractor (or None for novel pattern)
        and a boolean indicating if this was a match (True) or novel (False).

        IMPORTANT: Match and novel are mutually exclusive:
        - If a match is found (similarity > theta_match), return attractor and True
        - If no match (all similarities <= theta_match), return None and False

        Args:
            query: Query vector [head_dim]
            apply_decay: Whether to apply strength decay this step (default: True)

        Returns:
            (attractor_vector or None, is_match)
        """
        # Apply decay to all active attractors
        if apply_decay and self.num_active > 0:
            self._apply_decay()

        # If no attractors exist, this is definitely novel
        if self.num_active == 0:
            return None, False

        # Get active attractors
        active_vectors = self.attractor_vectors[:self.num_active]
        active_strengths = self.attractor_strengths[:self.num_active]

        # Compute similarities
        similarities = self._cosine_similarity(query, active_vectors)

        # Find best match
        best_idx = torch.argmax(similarities)
        best_similarity = similarities[best_idx]

        # Check if similarity exceeds threshold
        if best_similarity > self.theta_match:
            # MATCH: strengthen existing attractor
            self._strengthen_attractor(best_idx)
            return self.attractor_vectors[best_idx].clone(), True
        else:
            # NOVEL: no match found
            return None, False

    def _strengthen_attractor(self, idx: int):
        """
        Increase strength of attractor at given index.

        Args:
            idx: Index of attractor to strengthen
        """
        self.attractor_strengths[idx] = torch.clamp(
            self.attractor_strengths[idx] + self.alpha,
            max=10.0  # Cap maximum strength
        )

    def _apply_decay(self):
        """
        Apply exponential decay to all active attractor strengths.
        Evict attractors that fall below S_min threshold.
        """
        if self.num_active == 0:
            return

        # Decay strengths
        self.attractor_strengths[:self.num_active] *= self.lambda_decay

        # Find attractors below threshold
        mask = self.attractor_strengths[:self.num_active] >= self.S_min

        # Count remaining attractors
        new_num_active = mask.sum().item()

        if new_num_active < self.num_active:
            # Compact: move surviving attractors to front
            surviving_indices = torch.where(mask)[0]

            for i, idx in enumerate(surviving_indices):
                if i != idx:
                    self.attractor_vectors[i] = self.attractor_vectors[idx]
                    self.attractor_strengths[i] = self.attractor_strengths[idx]

            # Zero out removed slots
            self.attractor_vectors[new_num_active:self.num_active] = 0
            self.attractor_strengths[new_num_active:self.num_active] = 0

            self.num_active = torch.tensor(new_num_active, dtype=torch.long)

    def add_attractor(self, vector: torch.Tensor) -> bool:
        """
        Add a new attractor to the field.

        Args:
            vector: New attractor vector [head_dim]

        Returns:
            True if attractor was added, False if field is full
        """
        if self.num_active >= self.max_attractors:
            # Field is full - could implement eviction policy here
            # For now, just reject
            return False

        # Add new attractor
        idx = self.num_active.item()
        self.attractor_vectors[idx] = vector.clone()
        self.attractor_strengths[idx] = self.S_init
        self.num_active += 1

        return True

    def get_state(self) -> dict:
        """Return current state for inspection/visualization."""
        return {
            "num_active": self.num_active.item(),
            "vectors": self.attractor_vectors[:self.num_active].clone(),
            "strengths": self.attractor_strengths[:self.num_active].clone(),
        }

    def reset(self):
        """Clear all attractors."""
        self.attractor_vectors.zero_()
        self.attractor_strengths.zero_()
        self.num_active = torch.tensor(0, dtype=torch.long)
