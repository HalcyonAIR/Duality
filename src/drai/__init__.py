"""
DRAI (Dynamic Resonance AI) - V2 Experimental Development

⚠️ WARNING: This is a PRIVATE research repository for V2 development.
For production-ready V1, see: https://github.com/HalcyonAIR/Duality

V2 targets 1B-7B+ models with:
- Soft pattern matching (top-k probabilistic)
- Per-head field injection
- True K/V augmentation
- Multi-layer coordination
- Cloud emergence diagnostics

Usage (V1 baseline):
    >>> from drai import apply_drai_v1, get_v1_conservative_config
    >>> from transformers import AutoModelForCausalLM
    >>>
    >>> model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-410m")
    >>> model = apply_drai_v1(model, config=get_v1_conservative_config())
"""

# Core V1 components (baseline)
from .resonance_layer_v1 import DraiResonanceLayerV1
from .config import (
    DraiV1Config,
    DraiV1Hyperparameters,
    get_v1_conservative_config,
    get_v1_standard_config,
)

# High-level V1 API
from .apply_v1 import apply_drai_v1, get_drai_v1_stats

# Version
__version__ = "2.0.0-dev"

__all__ = [
    # V1 API (production-ready)
    "apply_drai_v1",
    "get_drai_v1_stats",

    # Configuration
    "DraiV1Config",
    "DraiV1Hyperparameters",
    "get_v1_conservative_config",
    "get_v1_standard_config",

    # Low-level components (for advanced users)
    "DraiResonanceLayerV1",
]
