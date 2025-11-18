# Attractor Memory Policy

This document defines the **memory update rules** for the DRAI attractor field. These rules govern how patterns are stored, reinforced, decayed, and evicted, forming the core behavior of the resonance cortex.

## Overview

The attractor field is a **bounded memory substrate** that maintains up to `max_attractors` stable pattern representations. Unlike traditional neural memory systems (e.g., Hopfield networks, LSH, vector databases), the DRAI attractor field enforces strict principles:

1. **Immutability**: Attractor vectors never change after creation
2. **Strength dynamics**: Only strength values change (strengthen, decay, evict)
3. **Mutual exclusivity**: Each query either matches OR is novel, never both
4. **Graceful forgetting**: Weak attractors are evicted, not corrupted

## Core Data Structures

### Attractor Vector (`attractor_vectors`)
- **Type**: `Tensor[max_attractors, head_dim]`
- **Mutability**: **IMMUTABLE** after creation
- **Purpose**: Stores the canonical pattern representations
- **Initialization**: Zeros
- **Update rule**: **NEVER UPDATED** (only written once on creation)

### Attractor Strength (`attractor_strengths`)
- **Type**: `Tensor[max_attractors]`
- **Mutability**: **MUTABLE** (changes every step)
- **Purpose**: Tracks relevance/recency of each attractor
- **Initialization**: `S_init` when created
- **Update rules**:
  - On match: `S[i] += α`
  - Every step: `S[i] *= λ_decay`
  - On eviction: `S[i] < S_min` triggers removal

### Active Count (`num_active`)
- **Type**: Scalar integer
- **Purpose**: Tracks how many attractors are currently active
- **Range**: `[0, max_attractors]`

## Hyperparameters

| Parameter | Symbol | Default | Range | Description |
|-----------|--------|---------|-------|-------------|
| Match threshold | θ_match | 0.85 | [0, 1] | Cosine similarity threshold for matching |
| Strength increment | α | 0.1 | (0, ∞) | Strength boost on match |
| Decay factor | λ_decay | 0.95 | [0, 1] | Exponential decay per step |
| Initial strength | S_init | 1.0 | (0, ∞) | Strength assigned to new attractors |
| Minimum strength | S_min | 0.1 | (0, ∞) | Eviction threshold |
| Max attractors | N_max | 64 | [1, ∞) | Capacity limit |

## Memory Update Algorithm

### Forward Pass (Query)

Given a query vector `q ∈ ℝ^d`, the attractor field performs the following:

```
1. DECAY:
   For all i ∈ [0, num_active):
       S[i] ← S[i] · λ_decay

   EVICTION:
   For all i where S[i] < S_min:
       Remove attractor i
       Compact memory (shift remaining attractors)
       num_active ← num_active - 1

2. SIMILARITY:
   For all i ∈ [0, num_active):
       sim[i] ← cosine_similarity(q, V[i])

   best_idx ← argmax(sim)
   best_sim ← sim[best_idx]

3. MATCH vs NOVEL:
   if best_sim > θ_match:
       # MATCH
       S[best_idx] ← S[best_idx] + α
       return V[best_idx], True
   else:
       # NOVEL
       return None, False
```

### Adding New Attractor

When a novel pattern is detected (`forward` returned `(None, False)`):

```
if num_active < N_max:
    idx ← num_active
    V[idx] ← q.detach().clone()  # IMMUTABLE copy
    S[idx] ← S_init
    num_active ← num_active + 1
    return True
else:
    # Field is full, cannot add
    return False
```

## Design Principles

### Principle 1: Immutability

**Rule**: Once an attractor vector is created, it **NEVER** changes.

**Rationale**:
- Preserves pattern identity
- Prevents concept drift
- Enables stable attractors (hence the name)
- Separates "what" (vector) from "how relevant" (strength)

**Rejected alternatives**:
- ❌ Hopfield-style updates (vectors converge toward inputs)
- ❌ Running average (vectors blur over time)
- ❌ Gradient-based updates (vectors drift)

**Implementation**:
```python
# On creation:
self.attractor_vectors[idx] = vector.detach().clone()

# NEVER:
self.attractor_vectors[idx] = new_value  # ❌ FORBIDDEN
self.attractor_vectors[idx] += delta     # ❌ FORBIDDEN
```

### Principle 2: Mutual Exclusivity

**Rule**: A query either **matches** an existing attractor OR is **novel**. Never both.

**Rationale**:
- Clean semantics
- Predictable behavior
- Binary decision boundary (the "Beverly Band" at θ_match)

**Implementation**:
```python
if similarity > theta_match:
    return attractor, True   # MATCH
else:
    return None, False       # NOVEL
```

**Rejected alternatives**:
- ❌ Soft matching (blend multiple attractors)
- ❌ Partial updates (strengthen by degree of similarity)
- ❌ Multi-match (return all above threshold)

### Principle 3: Strength as Recency + Importance

**Rule**: Strength increases on match, decays otherwise.

**Dynamics**:
```
S(t+1) = S(t) · λ_decay              (if not matched)
S(t+1) = S(t) · λ_decay + α          (if matched)
```

**Steady-state for pattern matched every k steps**:
```
S_steady = α / (1 - λ_decay^k)
```

**Examples** (α=0.1, λ_decay=0.95):
- Matched every step: `S → α/(1-λ) = 0.1/0.05 = 2.0`
- Matched every 5 steps: `S → 0.1/(1-0.95^5) ≈ 0.44`
- Never matched: `S → 0` (exponential decay)

**Rationale**:
- Frequently accessed patterns stay strong
- Dormant patterns can be revived (if re-accessed)
- Natural forgetting without catastrophic interference

### Principle 4: Graceful Eviction

**Rule**: Attractors below `S_min` are removed and memory is compacted.

**Eviction process**:
1. Identify survivors: `mask = (S >= S_min)`
2. Compact memory: `V[:n_survivors] = V[survivors]`
3. Zero evicted slots: `V[n_survivors:] = 0`
4. Update count: `num_active = n_survivors`

**Rationale**:
- Prevents memory waste
- No lingering weak attractors
- Clean slate for new patterns
- No corruption of existing patterns

**Rejected alternatives**:
- ❌ Overwriting weakest attractor (loses predictability)
- ❌ Keeping weak attractors (wastes capacity)
- ❌ Soft deletion (ambiguous state)

## Behavioral Guarantees

### Guarantee 1: Capacity Bound
```
∀t: num_active ≤ max_attractors
```

### Guarantee 2: Strength Non-Negativity
```
∀i, t: S_i(t) ≥ 0
```

### Guarantee 3: Vector Immutability
```
∀i: once V_i is set, V_i(t) = V_i(t+1) = ... until eviction
```

### Guarantee 4: Deterministic Matching
```
Same query q with same field state → same result
```

## Tuning Guidelines

### High Precision Memory (strict matching)
```python
theta_match = 0.95   # Very strict
alpha = 0.05         # Slow strengthening
lambda_decay = 0.98  # Slow decay
S_min = 0.2          # Keep even weak attractors
```

### High Recall Memory (fuzzy matching)
```python
theta_match = 0.75   # Relaxed matching
alpha = 0.2          # Fast strengthening
lambda_decay = 0.9   # Fast decay
S_min = 0.1          # Evict weak quickly
```

### Balanced (default)
```python
theta_match = 0.85
alpha = 0.1
lambda_decay = 0.95
S_min = 0.1
```

## Integration with Transformer

### Resonance Layer Flow

```
1. Transformer computes Q, K, V for all heads
   → Q: [seq, batch, num_heads, head_dim]

2. Extract representative query:
   → q_rep = mean(Q, dim=[0,1,2])  # [head_dim]

3. Query attractor field:
   → attractor, is_match = field(q_rep)

4. If novel, add:
   → field.add_attractor(q_rep)

5. Project to K/V space:
   → k_synthetic = key_proj(attractor)
   → v_synthetic = val_proj(attractor)

6. Concatenate with standard heads:
   → K_aug = [K, k_synthetic]  # [seq, batch, num_heads+1, head_dim]
   → V_aug = [V, v_synthetic]

7. Standard attention:
   → context = attention(Q, K_aug, V_aug)
```

### Softmax Arbitration

The transformer's attention softmax naturally decides when to trust the resonance head:

```
attention_weights = softmax(Q @ K_aug^T / sqrt(d))
```

- If resonance head is relevant: high weight
- If token-based memory is better: low weight
- Model learns this during training

## Comparison to Related Systems

| System | Vector Update | Capacity | Eviction | Strength |
|--------|---------------|----------|----------|----------|
| **DRAI Attractors** | Immutable | Bounded | Yes (threshold) | Mutable |
| Hopfield Networks | Mutable (energy minimization) | Bounded | No | N/A |
| Vector Databases | Immutable | Unbounded | No | N/A |
| Sparse Distributed Memory | Immutable (addresses) | Bounded | No | Counter-based |
| Self-Organizing Maps | Mutable (competitive learning) | Fixed grid | No | Implicit |

## Mathematical Notation Summary

- `q`: Query vector ∈ ℝ^d
- `V[i]`: Attractor vector i ∈ ℝ^d
- `S[i]`: Strength of attractor i ∈ ℝ₊
- `sim(q, V[i])`: Cosine similarity ∈ [-1, 1]
- `θ_match`: Match threshold ∈ [0, 1]
- `α`: Strength increment ∈ ℝ₊
- `λ_decay`: Decay factor ∈ [0, 1]
- `S_init`: Initial strength ∈ ℝ₊
- `S_min`: Minimum strength ∈ ℝ₊
- `N_max`: Maximum attractors ∈ ℕ

## Implementation Checklist

- [x] Attractor vectors are `torch.Tensor` buffers (not parameters)
- [x] Vectors are `.detach().clone()` on creation
- [x] Decay applied BEFORE similarity check
- [x] Eviction compacts memory (no gaps)
- [x] Add fails gracefully when at capacity
- [x] Cosine similarity used (L2 normalized)
- [x] Reset clears all state
- [x] Get_stats returns current field state

## Future Extensions

### Considered but Not Implemented

1. **Hierarchical Attractors**: Multi-level abstraction
2. **Attractor Merging**: Combine similar attractors
3. **Dynamic θ_match**: Adaptive threshold
4. **Context-Dependent Strength**: Different strengths per context
5. **Attractor Deletion API**: Manual removal by index

These are intentionally omitted to maintain simplicity and predictability in the initial design.

---

**Version**: 1.0
**Last Updated**: 2025-11-18
**Status**: Implemented and Tested
