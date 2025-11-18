# Tests

Unit and integration tests for the DRAI resonance system.

## Structure

- **unit/** - Unit tests for individual components
  - `test_resonance_layer.py` - DraiResonanceLayer tests
  - `test_attractor.py` - Attractor accumulation and decay tests
  - `test_pattern_detection.py` - Pattern matching logic tests

- **integration/** - Integration tests
  - `test_transformer_integration.py` - Full transformer + DRAI tests
  - `test_synthetic_kv.py` - Synthetic K/V injection tests

## Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/unit/test_attractor.py

# Run with coverage
pytest --cov=src/drai tests/
```

## Test Coverage Goals

- ✅ Attractor creation and strengthening
- ✅ Pattern matching vs novel detection (mutual exclusivity)
- ✅ Strength decay over time
- ✅ Attractor eviction when below threshold
- ✅ Synthetic K/V generation with correct shapes
- ✅ Integration with transformer attention mechanism
- ✅ Gradient flow through resonance layer

## Key Test Cases

1. **Repeated Pattern**: Same input should strengthen existing attractor
2. **Novel Pattern**: New input should create new attractor
3. **Decay**: Unused attractors should decay and eventually be evicted
4. **Memory Limit**: System should handle max attractor count gracefully
5. **Edge Cases**: Zero vectors, identical patterns, extreme strength values
