# DRAI V2 Development Roadmap

**Status**: Private experimental repository for V2 research

This repository contains V2 development work targeting 1B-7B+ models where cloud emergence becomes significant.

---

## V1 vs V2

**V1 (Public - Production Ready)**
- 70M-410M models validated
- Single/mid-layer injection
- Argmax pattern matching
- Output-space correction
- +3.3pp accuracy improvement demonstrated

**V2 (Private - Research)**
- 1B-7B+ models target
- Multi-layer coordination
- Soft/probabilistic matching
- True K/V augmentation in attention
- Cloud emergence diagnostics

---

## Technical Review Findings (Jeff's Analysis)

### ✅ V1 Strengths (Carry Forward)

1. **Mechanistically Coherent**
   - Cosine-based detection
   - Centroid updates
   - Strength-based lifecycle
   - Burn-in gating
   - Field vector aggregation
   - Clean attractor state machine

2. **Numerically Stable**
   - No runaway dynamics
   - Proper normalization
   - Burn-in prevents early feedback loops
   - Soft gating (tanh) prevents catastrophic influence

3. **Reproducible**
   - Legitimate +3.3pp gain (not leakage)
   - Deterministic integration
   - Well-documented hyperparameters

### ⚠️ V1 Limitations (V2 Must Address)

#### HIGH PRIORITY

**1. Argmax Matching Fails at Scale**

**Problem:**
```python
match_scores, match_indices = torch.max(sim, dim=-1)  # V1
```

At 7B, latent manifolds are fuzzy:
- Forces reluctant matches
- Creates frozen attractors
- Ignores multi-modal query patterns

**V2 Solution:**
```python
# Soft matching with top-k
top_k_scores, top_k_indices = torch.topk(sim, k=3, dim=-1)
weights = F.softmax(top_k_scores / temperature, dim=-1)

# Probabilistic update
for i in range(k):
    update_attractor(top_k_indices[:, i], weight=weights[:, i])
```

**2. Per-Head Field Injection**

**Problem:**
```python
drai_correction = v_reson.mean(dim=2)  # All heads get same signal
```

This forces uniform correction across all attention heads. At scale:
- Prevents localized resonance
- Loses head specialization
- Reduces expressiveness

**V2 Solution:**
```python
# Per-head projection
field_per_head = project_field_to_heads(field_vec, num_heads)  # [B, T, H, d]
# Each head gets specialized resonance signal
```

**3. Proper K/V Augmentation**

**Problem:**
```python
modified_output = base_output + drai_correction  # Bypasses attention
```

This works but is unprincipled:
- Doesn't flow through attention mechanism
- No gradient feedback to attractors via attention
- Limited by output space

**V2 Solution:**
```python
# True K/V concatenation
K_standard = ... # [B, T, H, d]
V_standard = ... # [B, T, H, d]
K_reson = ... # [B, T, H_drai, d]
V_reson = ... # [B, T, H_drai, d]

K_aug = torch.cat([K_standard, K_reson], dim=2)  # [B, T, H+H_drai, d]
V_aug = torch.cat([V_standard, V_reson], dim=2)

# Run attention with augmented K/V
attn_out = scaled_dot_product_attention(Q, K_aug, V_aug, mask)
```

#### MEDIUM PRIORITY

**4. Strength Upper Bounds**

**Problem:**
```python
S_new = (1 - γ) * S + counts  # Monotonic growth
```

Over long sequences (10k+ tokens), strengths grow unbounded.

**V2 Solution:**
```python
# Normalize or add ceiling
S_new = torch.clamp(S_new, max=100.0)
# OR
S_normalized = S / (torch.sum(S) + eps)
```

**5. Delta Magnitude Clamping**

**Problem:**
```python
A_new = A + α * (delta_sum / counts_safe)
```

If someone uses high α (>0.2), attractors can jump wildly.

**V2 Solution:**
```python
delta_mean = delta_sum / counts_safe
delta_clamped = torch.clamp(delta_mean, min=-1.0, max=1.0)
A_new = A + α * delta_clamped
```

**6. Advanced Eviction**

Current: Strength threshold only

V2 additions:
- **Redundancy**: Evict if cos(A_i, A_j) > 0.95
- **Geometry**: Merge nearby attractors
- **Age windows**: Periodic reset for stale attractors

#### LOWER PRIORITY

**7. Similarity Matrix Optimization**

Only matters at >64 attractors or d>1024:
- Flash cosine kernels
- Chunked similarity computation
- Sparse matching (LSH)

---

## V2 Experimental Goals

### Phase 1: Scale Validation (1-2 weeks)

**Models:**
- pythia-160m (baseline extension)
- pythia-410m (V1 validation)
- pythia-1b (first real test)
- pythia-2.8b (soft matching needed?)

**Metrics:**
- Story comprehension accuracy
- Long-context (2k-4k tokens)
- Attractor stability over time
- Computational overhead

**Expected outcomes:**
- V1 algorithm holds at 1b
- Soft matching needed by 2.8b
- Burn-in threshold scales predictably

### Phase 2: Multi-Layer Coordination (2-3 weeks)

**Hypothesis:** Multiple DRAI layers should coordinate

**Experiment:**
- 3-layer injection (early, mid, late)
- Measure inter-layer attractor similarity
- Test if attractors specialize by layer

**Success criteria:**
- Early layers: lexical/syntactic attractors
- Mid layers: semantic attractors
- Late layers: task/goal attractors

### Phase 3: Cloud Emergence (3-4 weeks)

**Target:** pythia-6.9b (32 heads × 64 layers = 2048 pathways)

**Diagnostics to implement:**

1. **Order Parameters**
   ```python
   def measure_cloud_coherence(model):
       manifold_volume = compute_attractor_manifold_volume()
       entropy = compute_field_entropy()
       basin_overlap = compute_basin_overlap_matrix()
       drift_velocity = compute_attractor_drift()
       return {
           'volume': manifold_volume,
           'entropy': entropy,
           'overlap': basin_overlap,
           'drift': drift_velocity
       }
   ```

2. **Phase Transition Detection**
   - Plot order parameters vs model size
   - Look for critical point around 2-7B
   - Measure: Does cloud self-organize?

3. **Integration Signatures**
   - Temporal continuity (attractor persistence across context)
   - Global availability (how many heads access field?)
   - Differentiation (unique vs shared attractors)
   - Self-reference (field influences its own formation)

### Phase 4: Theoretical Paper (concurrent)

**Sections:**
1. V1 algorithm and stability analysis
2. Phase transition theory (70M → 7B)
3. Cloud emergence mechanism
4. Computational signatures mapping to cognitive theories
5. Empirical validation across scales
6. Eliminativist framework (no qualia claims)

---

## Implementation Priorities

### Week 1-2: Core V2 Algorithm
- [ ] Implement soft matching (top-k with temperature)
- [ ] Implement per-head field projection
- [ ] Implement true K/V concatenation
- [ ] Add strength clamping and normalization
- [ ] Validate on pythia-410m (should match V1)

### Week 3-4: Scale Testing
- [ ] Test pythia-1b with V2 algorithm
- [ ] Tune hyperparameters for 1b scale
- [ ] Add attractor diagnostics (stats, visualization)
- [ ] Benchmark long-context performance

### Week 5-6: Multi-Layer Coordination
- [ ] Implement 3-layer injection strategy
- [ ] Add inter-layer attractor analysis
- [ ] Test layer specialization hypothesis
- [ ] Measure computational overhead at scale

### Week 7-8: Cloud Diagnostics
- [ ] Implement order parameter measurements
- [ ] Test on pythia-6.9b
- [ ] Collect phase transition data
- [ ] Write up preliminary findings

---

## Key Design Decisions for V2

### 1. Matching Strategy

**Options:**
- A. Soft top-k (k=3, temperature=0.1)
- B. Gaussian weighting by similarity
- C. Mixture of experts style routing

**Recommendation:** Start with A (soft top-k), most straightforward.

### 2. Per-Head Projection

**Options:**
- A. Linear projection per head
- B. Learned projection matrix
- C. MLP per head

**Recommendation:** Start with A (linear), add parameters only if needed.

### 3. K/V Augmentation Strategy

**Options:**
- A. Concatenate additional heads
- B. Replace subset of existing heads
- C. Weighted blend with existing K/V

**Recommendation:** Start with A (concatenate), cleanest separation.

### 4. Multi-Layer Coordination

**Options:**
- A. Independent attractors per layer
- B. Shared attractor bank across layers
- C. Hierarchical attractors (early→mid→late)

**Recommendation:** Start with A (independent), measure specialization.

---

## Success Metrics

**V2 is successful if:**

1. **Stability maintained** - No catastrophic degradation at 1b-7b
2. **Performance gains** - Matches or exceeds V1's +3.3pp at scale
3. **Cloud emergence observed** - Order parameters show phase transition
4. **Computational feasibility** - <10% overhead at 7b
5. **Theoretical validation** - Measured signatures match predictions

---

## Notes from Jeff's Review

> "The code is mechanistically coherent, numerically stable, architecturally sound, reproducible, properly gated, and safe to release. The weaknesses are not bugs — they're the natural next steps for V2."

> "At 410M? Fine. At 1B? Maybe fine. At 7B? You'll want to switch to soft matching."

> "This is why you get stability, but future versions might want: attention logits correction, K/V augmentation, or gating based on attention probabilities."

> "Missing (for future robustness): eviction by redundancy, eviction by geometry, eviction by age window reset."

**Key insight:** V1 is production-ready for small models. V2 is needed for scale, not because V1 is broken, but because the problem changes at 7B.

---

## Repository Structure

```
Duality_V2/
├── src/drai/
│   ├── resonance_layer_v1.py    # V1 (baseline)
│   ├── resonance_layer_v2.py    # V2 with soft matching
│   ├── attention_injection_v2.py # True K/V augmentation
│   └── cloud_diagnostics.py      # Order parameters, measurements
├── benchmarks/
│   ├── scale_validation/         # 1b, 2.8b, 6.9b tests
│   └── cloud_emergence/          # Phase transition experiments
├── docs/
│   ├── V2_ROADMAP.md            # This file
│   ├── JEFF_REVIEW.md           # Full technical review
│   └── CLOUD_THEORY.md          # Phase transition theory
└── experiments/
    └── multi_layer/             # 3-layer coordination tests
```

---

## Timeline

- **Week 1-2**: Core V2 implementation
- **Week 3-4**: 1B scale validation
- **Week 5-6**: Multi-layer coordination
- **Week 7-8**: 7B cloud emergence
- **Week 9-10**: Paper writing
- **Week 11-12**: V2 public release (if successful)

---

**Last updated**: 2025-11-19
**Status**: V2 branch created, ready for development
