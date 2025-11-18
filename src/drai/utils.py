"""
Utility functions for DRAI attractor operations.
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def cosine_similarity(query: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity between a query vector and a set of vectors.

    Args:
        query: Query vector of shape [dim] or [batch, dim]
        vectors: Set of vectors of shape [N, dim]

    Returns:
        Similarities of shape [N] or [batch, N]
    """
    # Normalize query
    query_norm = F.normalize(query, p=2, dim=-1)

    # Normalize vectors
    vectors_norm = F.normalize(vectors, p=2, dim=-1)

    # Compute dot product (cosine similarity for normalized vectors)
    if query.dim() == 1:
        # Single query: [dim] @ [N, dim].T -> [N]
        similarity = torch.matmul(query_norm, vectors_norm.T)
    else:
        # Batch query: [batch, dim] @ [N, dim].T -> [batch, N]
        similarity = torch.matmul(query_norm, vectors_norm.T)

    return similarity


def normalize_vector(vector: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    L2-normalize a vector along the specified dimension.

    Args:
        vector: Input tensor
        dim: Dimension along which to normalize

    Returns:
        Normalized tensor
    """
    return F.normalize(vector, p=2, dim=dim)


def compute_diversity(vectors: torch.Tensor) -> float:
    """
    Compute diversity metric for a set of vectors.
    Diversity is measured as the average pairwise cosine distance.

    Args:
        vectors: Tensor of shape [N, dim]

    Returns:
        Diversity score in [0, 1] where 1 means maximum diversity
    """
    if vectors.shape[0] <= 1:
        return 0.0

    # Normalize vectors
    normalized = F.normalize(vectors, p=2, dim=-1)

    # Compute pairwise cosine similarities
    similarities = torch.matmul(normalized, normalized.T)

    # Extract upper triangle (excluding diagonal)
    N = vectors.shape[0]
    mask = torch.triu(torch.ones(N, N, device=vectors.device), diagonal=1)
    pairwise_sims = similarities[mask.bool()]

    # Diversity = 1 - average similarity
    avg_similarity = pairwise_sims.mean().item()
    diversity = 1.0 - avg_similarity

    return diversity


def create_identity_projection(dim: int, device: Optional[torch.device] = None) -> torch.nn.Linear:
    """
    Create a linear layer initialized as identity transformation.

    Args:
        dim: Dimension of the transformation
        device: Device to place the layer on

    Returns:
        Linear layer with identity weight and zero bias
    """
    linear = torch.nn.Linear(dim, dim, bias=False, device=device)
    torch.nn.init.eye_(linear.weight)
    return linear
