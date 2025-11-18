"""
Utility functions for DRAI module
"""

import torch
import numpy as np
from typing import List, Dict, Any


def visualize_attractor_strengths(attractor_state: Dict[str, Any]) -> str:
    """
    Create a simple text visualization of attractor strengths.

    Args:
        attractor_state: Dict from AttractorField.get_state()

    Returns:
        Formatted string showing attractor info
    """
    num_active = attractor_state["num_active"]
    strengths = attractor_state["strengths"]

    if num_active == 0:
        return "No active attractors"

    lines = [f"Active Attractors: {num_active}"]
    lines.append("-" * 40)

    for i, strength in enumerate(strengths):
        bar_length = int(strength.item() * 10)
        bar = "█" * bar_length
        lines.append(f"Attractor {i:2d}: {strength.item():.3f} {bar}")

    return "\n".join(lines)


def compute_attractor_diversity(attractor_state: Dict[str, Any]) -> float:
    """
    Measure diversity in the attractor field using pairwise distances.

    Args:
        attractor_state: Dict from AttractorField.get_state()

    Returns:
        Mean pairwise cosine distance (0 = identical, 1 = orthogonal, 2 = opposite)
    """
    vectors = attractor_state["vectors"]
    num_active = attractor_state["num_active"]

    if num_active < 2:
        return 0.0

    # Normalize vectors
    vectors_norm = torch.nn.functional.normalize(vectors, dim=-1)

    # Compute pairwise cosine similarities
    similarities = vectors_norm @ vectors_norm.T

    # Get upper triangle (excluding diagonal)
    mask = torch.triu(torch.ones_like(similarities), diagonal=1).bool()
    pairwise_sims = similarities[mask]

    # Convert to distances
    distances = 1.0 - pairwise_sims

    return distances.mean().item()


def get_attractor_summary(attractor_state: Dict[str, Any]) -> Dict[str, float]:
    """
    Get summary statistics about the attractor field.

    Args:
        attractor_state: Dict from AttractorField.get_state()

    Returns:
        Dictionary with summary metrics
    """
    num_active = attractor_state["num_active"]
    strengths = attractor_state["strengths"]

    if num_active == 0:
        return {
            "num_active": 0,
            "mean_strength": 0.0,
            "max_strength": 0.0,
            "min_strength": 0.0,
            "diversity": 0.0,
        }

    return {
        "num_active": num_active,
        "mean_strength": strengths.mean().item(),
        "max_strength": strengths.max().item(),
        "min_strength": strengths.min().item(),
        "diversity": compute_attractor_diversity(attractor_state),
    }


def inject_resonance_head(
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    k_reson: torch.Tensor,
    v_reson: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Inject resonance K/V into existing attention K/V tensors.

    This is the helper function for transformer integration.

    Args:
        key_layer: Original keys [seq_len, batch, num_heads, head_dim]
        value_layer: Original values [seq_len, batch, num_heads, head_dim]
        k_reson: Resonance key [seq_len, batch, 1, head_dim]
        v_reson: Resonance value [seq_len, batch, 1, head_dim]

    Returns:
        (augmented_keys, augmented_values) with shape [seq_len, batch, num_heads+1, head_dim]
    """
    # Concatenate along head dimension (dim=2)
    augmented_keys = torch.cat([key_layer, k_reson], dim=2)
    augmented_values = torch.cat([value_layer, v_reson], dim=2)

    return augmented_keys, augmented_values
