# DRAI Lessons Learned

Key insights from developing DRAI V1 and beyond.

---

## 1. DRAI is a Pure Algorithm

**Insight**: DRAI's core mechanics don't depend on:
- PyTorch semantics
- Gradients or autograd
- CUDA kernels
- Any specific tensor library

They depend only on:
- Vector geometry (dot products, norms)
- EMA-like centroid updates
- Phase-safe normalization
- Attractor gating
- Simple math operations

**Implication**: DRAI is portable to any language/runtime with basic linear algebra:
- **Rust** - for inference performance
- **JAX** - for TPU training
- **JavaScript** - browser inference
- **C/CUDA** - direct kernel implementation
- **NumPy** - CPU-only testing

**Practical benefit**: Unit tests can run without GPU dependencies, making CI/CD simpler and validation independent of framework quirks.

**Validation**: The algorithm was successfully implemented and tested in pure NumPy (see `tests/numpy_drai_test.py`), producing identical behavior to the PyTorch implementation.

---

## 2. Burn-in is Critical for Small Models

**Problem**: Early injection of resonance fields causes feedback loops and degraded output quality in small models (<1B params).

**Solution**: Burn-in threshold - don't inject until total_strength >= threshold (typically 50.0 for 410M).

**Key insight**: Strength grows super-linearly (~6-8 per token) due to query self-similarity during generation. A threshold of 50 ensures ~6-8 tokens of burn-in.

---

## 3. Soft Gating Prevents Catastrophic Influence

**Problem**: Hard injection of attractor fields can overwhelm the base model's predictions.

**Solution**: Soft gating with `tanh(total_strength) * max_influence_scale`

This ensures:
- Influence starts small and grows gradually
- Maximum influence is capped (0.15 for 410M, 0.3 for larger)
- Smooth transition as attractors strengthen

---

## 4. Field Vector > Individual Attractors

**Problem**: Injecting individual attractor matches creates noisy, unstable outputs.

**Solution**: Weighted mean field vector across all alive attractors.

The field vector approach:
- Naturally averages out noise
- Provides smoother gradients in representation space
- Scales better with attractor count

---

## 5. Conservative Layer Selection for Small Models

**Problem**: Injecting into all 24 layers of a small model overwhelms its capacity.

**Solution**: Mid-layer injection only (layer 12 for 24-layer models).

Middle layers are ideal because:
- Early layers handle syntax/structure
- Late layers handle output projection
- Middle layers handle semantic representation (where attractors belong)

---

## 6. Pattern Detection Must Be Strict

**Problem**: Loose matching (low theta_match) causes attractors to fire on unrelated patterns.

**Solution**: High cosine similarity threshold (0.8) combined with strength minimum check.

A query only reinforces an attractor if:
1. Similarity > theta_match (0.8)
2. Attractor strength > strength_min (1e-3)

Both conditions must be met - this prevents both false positives and zombie attractors.

---

*Last updated: 2025-11-20*
