"""
Dynamic Resonance AI (DRAI) Module

This package implements the resonance cortex for Project Duality.
It provides attention heads with persistent memory through attractor dynamics.
"""

__version__ = "0.1.0"

from .resonance_layer import DraiResonanceLayer, DraiResonanceHead
from .attractor import AttractorField
from .utils import (
    visualize_attractor_strengths,
    compute_attractor_diversity,
    get_attractor_summary,
    inject_resonance_head,
)

__all__ = [
    "DraiResonanceLayer",
    "DraiResonanceHead",
    "AttractorField",
    "visualize_attractor_strengths",
    "compute_attractor_diversity",
    "get_attractor_summary",
    "inject_resonance_head",
]
