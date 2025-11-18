# Attractor Memory and Update Policy

This document formalizes the design decisions for how attractors are created, updated, and evicted in the DRAI resonance system.

## Core Principles

### 1. Mutual Exclusivity: Match XOR Novel

**Rule:** A query vector is EITHER a match OR novel, never both.

```
if cosine_similarity(query, best_attractor) > θ_match:
    → MATCH: strengthen existing attractor
else:
    → NOVEL: potentially create new attractor
```

**Implementation:** See `AttractorField.forward()` in `src/drai/attractor.py:87`

**Rationale:** This prevents ambiguity and ensures clean pattern detection. A pattern either reinforces existing memory or creates new memory, but not both simultaneously.

### 2. Attractor Vectors Do Not Contract

**Rule:** Attractor vectors remain constant once created. They do NOT drift toward zero or toward new queries.

**What changes:**
- ✅ Attractor **strength** (S) increases on match
- ✅ Attractor **strength** (S) decays over time
- ❌ Attractor **vector** does NOT change

**Rationale:**
- Keeps attractors stable and interpretable
- Prevents gradient noise from corrupting memory
- Strength serves as a confidence/recency measure
- Vectors represent "pure" pattern templates

### 3. Strength Dynamics

**On Match:**
```python
S[i] = clamp(S[i] + α, max=10.0)
```
- Matched attractor strength increases by α (default: 0.1)
- Clamped to prevent unbounded growth

**On Decay (every forward pass):**
```python
S[i] = S[i] * λ_decay
```
- All active attractors decay exponentially (default: λ_decay = 0.95)
- Unused attractors gradually weaken

**On Eviction:**
```python
if S[i] < S_min:
    evict attractor[i]
```
- Attractors below threshold S_min (default: 0.1) are removed
- Memory is compacted to maintain contiguous active region

### 4. Pattern Detection Threshold

**Matching Criterion:**
```python
cosine_similarity(query, attractor) > θ_match
```

**Default:** θ_match = 0.85

**Tuning guidance:**
- **Higher θ** (0.9+): Stricter matching, more attractors created
- **Lower θ** (0.7-0.8): Looser matching, fewer attractors, broader generalization
- Sweet spot depends on task and latent space geometry

## Hyperparameters

| Parameter | Default | Description | Tuning Range |
|-----------|---------|-------------|--------------|
| `θ_match` | 0.85 | Cosine similarity threshold for match | 0.7 - 0.95 |
| `α` | 0.1 | Strength boost on match | 0.05 - 0.3 |
| `λ_decay` | 0.95 | Exponential decay rate per step | 0.9 - 0.99 |
| `S_init` | 1.0 | Initial strength for new attractors | 0.5 - 2.0 |
| `S_min` | 0.1 | Minimum strength before eviction | 0.05 - 0.3 |
| `max_attractors` | 64 | Maximum attractor capacity | 32 - 256 |

## Update Sequence

Each forward pass through the resonance layer:

1. **Decay Phase** (if enabled):
   - Multiply all active strengths by λ_decay
   - Evict attractors where S < S_min
   - Compact memory (move survivors to front)

2. **Query Phase**:
   - Compute cosine similarity between query and all active attractors
   - Find best match

3. **Decision Phase**:
   - **If** max_similarity > θ_match:
     - Mark as MATCH
     - Strengthen matched attractor: S += α
     - Return attractor vector
   - **Else:**
     - Mark as NOVEL
     - Return None
     - (Caller decides whether to add new attractor)

4. **Addition Phase** (in DraiResonanceLayer):
   - If NOVEL and field not full:
     - Add query as new attractor with strength S_init

## Rejected Alternatives

### Why not update attractor vectors on match?

**Rejected approach:**
```python
# DON'T DO THIS
attractor[i] = (1 - β) * attractor[i] + β * query
```

**Why rejected:**
- Introduces drift and instability
- Attractors lose their identity over time
- Gradient noise corrupts memory
- Makes visualization and interpretation harder

**Current approach:** Keep vectors frozen, use strength as the adaptive signal.

### Why not contract attractors toward zero?

**Rejected approach:**
```python
# DON'T DO THIS
attractor[i] = attractor[i] * 0.99
```

**Why rejected:**
- All attractors would eventually collapse to zero vector
- Meaningless in direction-based (cosine similarity) space
- Strength already provides forgetting mechanism

**Current approach:** Strength decay handles forgetting; vectors stay constant.

## Validation Tests

See `tests/unit/test_attractor.py` for comprehensive tests including:

- ✅ Mutual exclusivity of match vs novel
- ✅ Strength increases on match
- ✅ Strength decays over time
- ✅ Vectors do not change after creation
- ✅ Eviction when strength < S_min
- ✅ Memory compaction after eviction

## Future Enhancements

Potential improvements to explore:

1. **Adaptive thresholds:** θ_match varies based on field density
2. **Attractor merging:** Combine very similar attractors to save space
3. **Importance sampling:** Evict low-strength attractors when field is full
4. **Hierarchical attractors:** Multi-scale pattern detection
5. **Attention-weighted decay:** Decay based on attention scores, not just time

## References

- DESIGN.md - Overall architecture
- INSERTION_POINTS.md - Transformer integration
- src/drai/attractor.py - Implementation
