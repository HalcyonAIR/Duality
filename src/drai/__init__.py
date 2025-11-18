"""
DRAI (Dynamic Resonance AI) - Attractor-based memory for transformers.

This package implements a resonance cortex that forms stable attractor states
from recurring patterns in latent space, providing transformers with an
inseparable internal memory substrate.
"""

from .attractor import AttractorField
from .resonance_layer import DraiResonanceLayer
from .utils import cosine_similarity, normalize_vector

__version__ = "0.1.0"
__all__ = [
    "AttractorField",
    "DraiResonanceLayer",
    "cosine_similarity",
    "normalize_vector",
]
