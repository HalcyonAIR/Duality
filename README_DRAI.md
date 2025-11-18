# DRAI (Dynamic Resonance AI) - Attractor-Based Memory for Transformers

This directory contains the implementation of DRAI, a resonance cortex that provides transformers with an inseparable internal memory substrate through stable attractor states.

## 🧠 Core Concept

DRAI grafts a "second brain" onto transformer models - not through external retrieval, but through **internal attractors** that form naturally from recurring patterns in latent space.

### Key Innovation

- **Immutable Patterns**: Attractor vectors never drift
- **Strength Dynamics**: Only relevance changes, not identity
- **Natural Integration**: Acts as an extra attention head
- **Zero Architectural Overhead**: Just concatenate K/V

## 📁 Structure

```
src/drai/
├── __init__.py           # Package initialization
├── attractor.py          # AttractorField - the memory core
├── resonance_layer.py    # DraiResonanceLayer - transformer integration
└── utils.py              # Utility functions

tests/
├── unit/
│   ├── test_attractor.py         # 18 tests for AttractorField
│   └── test_resonance_layer.py   # 13 tests for DraiResonanceLayer
└── test_structured_patterns.py   # Integration tests

experiments/
├── 01_attractor_visualization.py  # Interactive demos
└── 02_pattern_recognition.py      # Performance benchmarks

docs/
└── ATTRACTOR_POLICY.md            # Complete specification
```

## 🚀 Quick Start

### Installation

```bash
pip install torch>=2.0.0
```

### Basic Usage

```python
import torch
from src.drai import AttractorField, DraiResonanceLayer

# Create an attractor field
field = AttractorField(
    head_dim=64,
    max_attractors=64,
    theta_match=0.85,
    alpha=0.1,
    lambda_decay=0.95
)

# Query with a pattern
query = torch.randn(64)
attractor, is_match = field(query)

if not is_match:
    # Novel pattern - add it
    field.add_attractor(query)
else:
    # Matched existing attractor (strengthened automatically)
    print(f"Matched attractor with similarity > 0.85")
```

### Integration with Transformer

```python
from src.drai import DraiResonanceLayer

# Create resonance layer
drai_layer = DraiResonanceLayer(
    hidden_size=2048,
    head_dim=64,
    num_heads=32
)

# In your attention forward pass:
query_layer = ... # [seq, batch, num_heads, head_dim]

# Get synthetic K/V from resonance
k_synthetic, v_synthetic = drai_layer(query_layer)

# Concatenate with standard attention
key_layer = torch.cat([key_layer, k_synthetic], dim=2)
value_layer = torch.cat([value_layer, v_synthetic], dim=2)

# Continue with standard attention
context = attention(query_layer, key_layer, value_layer)
```

## 🧪 Testing

### Run Unit Tests

```bash
# Run all tests
pytest tests/unit/ -v

# Run specific test file
pytest tests/unit/test_attractor.py -v
pytest tests/unit/test_resonance_layer.py -v
```

### Run Structured Pattern Tests

```bash
python tests/test_structured_patterns.py
```

### Run Experiments

```bash
# Visualization
python experiments/01_attractor_visualization.py

# Pattern recognition benchmarks
python experiments/02_pattern_recognition.py
```

## 🎯 Design Principles

### 1. Immutability
Attractor vectors **never change** after creation. Only strength values change.

```python
# On creation:
field.add_attractor(vector)  # Vector is frozen

# On match:
field(vector)  # Only strength increases, vector unchanged
```

### 2. Mutual Exclusivity
Each query either **matches** OR is **novel**, never both.

```python
attractor, is_match = field(query)
# is_match is True OR False, never ambiguous
```

### 3. Strength Dynamics
- **On match**: `strength += α` (reinforce)
- **Every step**: `strength *= λ_decay` (decay)
- **On eviction**: `strength < S_min` (remove)

### 4. Graceful Eviction
Weak attractors are removed cleanly, memory is compacted.

## ⚙️ Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `theta_match` | 0.85 | Similarity threshold for matching |
| `alpha` | 0.1 | Strength boost on match |
| `lambda_decay` | 0.95 | Decay factor per step |
| `S_init` | 1.0 | Initial strength for new attractors |
| `S_min` | 0.1 | Eviction threshold |
| `max_attractors` | 64 | Memory capacity |

### Tuning Guidelines

**High Precision** (strict matching):
```python
AttractorField(theta_match=0.95, alpha=0.05, lambda_decay=0.98, S_min=0.2)
```

**High Recall** (fuzzy matching):
```python
AttractorField(theta_match=0.75, alpha=0.2, lambda_decay=0.9, S_min=0.1)
```

## 📊 Performance

From `experiments/02_pattern_recognition.py`:

- **Recall Accuracy**: 100% for stored patterns
- **Noise Robustness**: Graceful degradation up to 50% noise
- **Scaling**: Handles 30+ patterns with 128-dim vectors
- **Interference**: Clean threshold-based matching

## 🔬 How It Works

### AttractorField

The core memory substrate:

1. **Store**: Immutable vectors with mutable strengths
2. **Query**: Compare via cosine similarity
3. **Match**: If similarity > θ, strengthen and return
4. **Novel**: If similarity ≤ θ, return None
5. **Decay**: All strengths decay each step
6. **Evict**: Remove when strength < S_min

### DraiResonanceLayer

The transformer integration:

1. **Extract**: Take mean of query layer (representative query)
2. **Query**: Check attractor field
3. **Add**: If novel, add to field
4. **Project**: Transform attractor → K/V space
5. **Expand**: Broadcast to [seq, batch, 1, head_dim]
6. **Return**: Synthetic K/V for concatenation

### Transformer Integration

```
Standard Attention:                 With DRAI:
┌─────────────────┐                ┌─────────────────┐
│  Q: [s,b,32,d]  │                │  Q: [s,b,32,d]  │
│  K: [s,b,32,d]  │                │  K: [s,b,33,d]  │ ← +1 head
│  V: [s,b,32,d]  │                │  V: [s,b,33,d]  │ ← +1 head
└─────────────────┘                └─────────────────┘
        │                                  │
        ▼                                  ▼
  [Attention]                        [Attention]
        │                                  │
        ▼                                  ▼
   32 token-based                  32 token-based
   memory heads                    + 1 pattern-based head
```

## 📚 Documentation

- **[ATTRACTOR_POLICY.md](../ATTRACTOR_POLICY.md)**: Complete memory policy specification
- **[DESIGN.md](../DESIGN.md)**: High-level architecture
- **[INSERTION_POINTS.md](../INSERTION_POINTS.md)**: Transformer integration guide
- **[Glossary](../Glossary)**: Terminology reference

## 🎓 Citation

If you use DRAI in your research, please cite:

```
@software{drai2024,
  title={DRAI: Dynamic Resonance AI - Attractor-Based Memory for Transformers},
  author={HalcyonAIR},
  year={2024},
  url={https://github.com/HalcyonAIR/Duality}
}
```

## 📝 License

See [LICENSE](../LICENSE) for details.

## 🤝 Contributing

Contributions welcome! Please ensure:

1. All tests pass: `pytest tests/ -v`
2. Code follows existing style
3. New features include tests
4. Documentation is updated

## 🔮 Future Directions

- Hierarchical attractors (multi-level abstraction)
- Dynamic threshold adaptation
- Context-dependent strength
- Attractor merging for similar patterns
- Integration with GPT-NeoX and GPT-J

---

**Version**: 0.1.0
**Status**: Implemented and Tested
**Last Updated**: 2025-11-18
