"""
AttractorField - The core memory substrate for DRAI.

This module implements a field of stable attractor states that capture
recurring patterns in latent space. Attractors are immutable vectors with
mutable strength values, enabling clean separation between pattern identity
and pattern relevance.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from .utils import cosine_similarity


class AttractorField(nn.Module):
    """
    A field of attractor states representing stable memory patterns.

    Design Principles:
    1. Immutability: Attractor vectors never change after creation
    2. Strength dynamics: Only strength values change (strengthen, decay, evict)
    3. Mutual exclusivity: Each query either matches OR is novel, never both
    4. Graceful forgetting: Weak attractors are evicted, not corrupted

    Args:
        head_dim: Dimensionality of attractor vectors
        max_attractors: Maximum number of attractors to maintain
        theta_match: Similarity threshold for matching (default: 0.85)
        alpha: Strength increment on match (default: 0.1)
        lambda_decay: Decay factor applied each step (default: 0.95)
        S_init: Initial strength for new attractors (default: 1.0)
        S_min: Minimum strength before eviction (default: 0.1)
        device: Device to place tensors on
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
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        self.head_dim = head_dim
        self.max_attractors = max_attractors
        self.theta_match = theta_match
        self.alpha = alpha
        self.lambda_decay = lambda_decay
        self.S_init = S_init
        self.S_min = S_min
        self.device = device or torch.device("cpu")

        # Attractor storage - vectors are IMMUTABLE after creation
        self.register_buffer(
            "attractor_vectors",
            torch.zeros(max_attractors, head_dim, device=self.device),
        )

        # Attractor strengths - MUTABLE, change with reinforcement and decay
        self.register_buffer(
            "attractor_strengths",
            torch.zeros(max_attractors, device=self.device),
        )

        # Track how many attractors are currently active
        self.register_buffer(
            "num_active",
            torch.tensor(0, dtype=torch.long, device=self.device),
        )

    def forward(
        self, query: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], bool]:
        """
        Query the attractor field with a latent vector.

        This is the core operation: determine if the query matches an existing
        attractor (and strengthen it) or is novel (and should be added).

        Args:
            query: Query vector of shape [head_dim]

        Returns:
            Tuple of:
            - attractor_vector: The matched or newly created attractor [head_dim]
                               or None if field is full and no match found
            - is_match: True if matched existing attractor, False if novel
        """
        # Apply decay to all attractors FIRST (every forward pass)
        self._apply_decay()

        # If no active attractors, this is definitely novel
        if self.num_active == 0:
            return None, False

        # Get active attractors
        active_vectors = self.attractor_vectors[: self.num_active]
        active_strengths = self.attractor_strengths[: self.num_active]

        # Compute similarities
        similarities = cosine_similarity(query, active_vectors)

        # Find best match
        best_idx = similarities.argmax()
        best_similarity = similarities[best_idx]

        # Mutual exclusivity: either MATCH or NOVEL, never both
        if best_similarity > self.theta_match:
            # MATCH: Strengthen and return the attractor
            self._strengthen_attractor(best_idx.item())
            return self.attractor_vectors[best_idx].clone(), True
        else:
            # NOVEL: Return None to signal new attractor should be added
            return None, False

    def add_attractor(self, vector: torch.Tensor) -> bool:
        """
        Add a new attractor to the field.

        The vector is stored immutably and assigned initial strength.

        Args:
            vector: Vector to add as new attractor [head_dim]

        Returns:
            True if attractor was added, False if field is full
        """
        if self.num_active >= self.max_attractors:
            return False

        # Store vector (IMMUTABLE from this point forward)
        idx = self.num_active.item()
        self.attractor_vectors[idx] = vector.detach().clone()

        # Assign initial strength
        self.attractor_strengths[idx] = self.S_init

        # Increment active count
        self.num_active += 1

        return True

    def _strengthen_attractor(self, idx: int) -> None:
        """
        Strengthen an attractor by incrementing its strength.

        Note: Only strength changes, the vector remains IMMUTABLE.

        Args:
            idx: Index of attractor to strengthen
        """
        self.attractor_strengths[idx] += self.alpha

    def _apply_decay(self) -> None:
        """
        Apply exponential decay to all active attractors.

        Attractors below the minimum strength threshold are evicted.
        """
        if self.num_active == 0:
            return

        # Decay all active strengths
        self.attractor_strengths[: self.num_active] *= self.lambda_decay

        # Find attractors that survive (strength >= S_min)
        active_strengths = self.attractor_strengths[: self.num_active]
        survivors_mask = active_strengths >= self.S_min

        # Count survivors
        num_survivors = survivors_mask.sum().item()

        # If all survive, nothing to do
        if num_survivors == self.num_active:
            return

        # Compact memory: keep only survivors
        if num_survivors > 0:
            survivor_indices = survivors_mask.nonzero(as_tuple=True)[0]
            self.attractor_vectors[:num_survivors] = self.attractor_vectors[
                survivor_indices
            ]
            self.attractor_strengths[:num_survivors] = self.attractor_strengths[
                survivor_indices
            ]

        # Zero out the evicted slots
        self.attractor_vectors[num_survivors : self.num_active] = 0
        self.attractor_strengths[num_survivors : self.num_active] = 0

        # Update active count
        self.num_active = torch.tensor(
            num_survivors, dtype=torch.long, device=self.device
        )

    def get_active_attractors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get all currently active attractors.

        Returns:
            Tuple of:
            - vectors: Active attractor vectors [num_active, head_dim]
            - strengths: Active attractor strengths [num_active]
        """
        n = self.num_active.item()
        return (
            self.attractor_vectors[:n].clone(),
            self.attractor_strengths[:n].clone(),
        )

    def reset(self) -> None:
        """
        Clear all attractors and reset the field to empty state.
        """
        self.attractor_vectors.zero_()
        self.attractor_strengths.zero_()
        self.num_active.zero_()

    def get_stats(self) -> dict:
        """
        Get statistics about the current state of the attractor field.

        Returns:
            Dictionary with keys:
            - num_active: Number of active attractors
            - max_strength: Maximum strength value
            - min_strength: Minimum strength value
            - mean_strength: Mean strength value
            - capacity_used: Fraction of capacity used
        """
        n = self.num_active.item()

        if n == 0:
            return {
                "num_active": 0,
                "max_strength": 0.0,
                "min_strength": 0.0,
                "mean_strength": 0.0,
                "capacity_used": 0.0,
            }

        active_strengths = self.attractor_strengths[:n]

        return {
            "num_active": n,
            "max_strength": active_strengths.max().item(),
            "min_strength": active_strengths.min().item(),
            "mean_strength": active_strengths.mean().item(),
            "capacity_used": n / self.max_attractors,
        }

    def __repr__(self) -> str:
        stats = self.get_stats()
        return (
            f"AttractorField("
            f"active={stats['num_active']}/{self.max_attractors}, "
            f"mean_strength={stats['mean_strength']:.3f}, "
            f"theta_match={self.theta_match})"
        )
