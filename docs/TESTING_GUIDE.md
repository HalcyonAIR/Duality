# DRAI Testing Guide

**Date:** 2025-11-18
**Status:** Pre-Testing Phase
**Model Target:** GPT-J 6B with DRAI v0.9 Integration
**Configuration Files:** `configs/duality_6B_null.json` and `configs/duality_6B_active.json`

---

## Table of Contents

1. [Testing Philosophy](#testing-philosophy)
2. [Test Phases](#test-phases)
3. [Phase 1: Null Mode Validation](#phase-1-null-mode-validation)
4. [Phase 2: Active Mode Testing](#phase-2-active-mode-testing)
5. [Phase 3: Integration Testing](#phase-3-integration-testing)
6. [Phase 4: Performance Benchmarking](#phase-4-performance-benchmarking)
7. [Phase 5: Long-Term Memory Evaluation](#phase-5-long-term-memory-evaluation)
8. [Debugging Strategies](#debugging-strategies)
9. [Expected Behaviors](#expected-behaviors)
10. [Troubleshooting Guide](#troubleshooting-guide)

---

## Testing Philosophy

The DRAI integration follows a **progressive validation strategy**:

1. **Verify Plumbing** (Null Mode) — Ensure integration doesn't break existing functionality
2. **Observe Dynamics** (Active Mode) — Validate attractor formation and coupling behavior
3. **Measure Impact** (Integration Tests) — Compare outputs with and without DRAI
4. **Benchmark Performance** — Measure computational overhead and memory usage
5. **Evaluate Capabilities** — Test on tasks requiring long-term memory

**Key Principle:** Each phase builds confidence before moving to the next. Never skip null mode validation.

---

## Test Phases

### Overview

| Phase | Purpose | Config | Success Criteria |
|-------|---------|--------|------------------|
| **1. Null Mode** | Verify plumbing works | `duality_6B_null.json` | Outputs match vanilla model |
| **2. Active Mode** | Observe DRAI dynamics | `duality_6B_active.json` | Attractors form and decay |
| **3. Integration** | Validate attention changes | Both configs | K/V shapes correct, no crashes |
| **4. Performance** | Measure overhead | Both configs | <30% slowdown acceptable |
| **5. Memory Tasks** | Evaluate capabilities | Active config | Improved long-context performance |

---

## Phase 1: Null Mode Validation

### Objective

Verify that the DRAI integration **does not break existing functionality** when returning zero outputs.

### Configuration

Use `configs/duality_6B_null.json`:
```json
{
  "use_drai": true,
  "drai_mode": "null"
}
```

This configuration uses `DraiResonanceLayerV0`, which always returns zero tensors.

### Test Procedure

#### 1.1 Unit Test Execution

```bash
cd models/gpt-j-duality
pytest tests/test_drai_resonance_layer.py -v

# Expected output:
# ✓ test_drai_v0_output_shapes
# ✓ test_drai_v0_returns_zeros
# ✓ test_drai_null_mode_shapes
# ✓ test_drai_null_mode_returns_zeros
# ... (all 15 tests should pass)
```

**Success Criteria:**
- All unit tests pass
- No shape mismatches
- No dtype errors

#### 1.2 Model Initialization Test

```python
import jax
import jax.numpy as jnp
from mesh_transformer import CausalTransformer
import json

# Load null mode config
with open("configs/duality_6B_null.json") as f:
    config = json.load(f)

# Initialize model
model = CausalTransformer(config)

# Create dummy input
dummy_input = jnp.zeros((1, 128), dtype=jnp.int32)  # [batch=1, seq=128]

# Initialize parameters
rng = jax.random.PRNGKey(0)
params = model.init(rng, dummy_input)

print("✓ Model initialized successfully with DRAI in null mode")
```

**Success Criteria:**
- Model initializes without errors
- DRAI parameters present in parameter tree
- No shape warnings

#### 1.3 Forward Pass Test

```python
# Run forward pass
logits = model.apply(params, dummy_input)

print(f"Output shape: {logits.shape}")
# Expected: (1, 128, 50400) for [batch, seq, vocab_size]

print("✓ Forward pass completed successfully")
```

**Success Criteria:**
- Forward pass completes without errors
- Output shape matches expected `[batch, seq, vocab_size]`
- No NaN or Inf values in outputs

#### 1.4 Equivalence Test (Optional but Recommended)

Compare outputs with vanilla GPT-J model:

```python
# Load vanilla config (without DRAI)
with open("configs/6B.json") as f:
    vanilla_config = json.load(f)

vanilla_model = CausalTransformer(vanilla_config)
vanilla_params = vanilla_model.init(rng, dummy_input)

# Run both models
null_logits = model.apply(params, dummy_input)
vanilla_logits = vanilla_model.apply(vanilla_params, dummy_input)

# Compare outputs (should be close since DRAI returns zeros)
# Note: They won't be exactly equal due to parameter initialization differences
# But the shapes and behavior should match
print(f"Null mode shape: {null_logits.shape}")
print(f"Vanilla shape: {vanilla_logits.shape}")
```

**Success Criteria:**
- Both models produce same output shape
- No crashes or errors in either model
- Behavior is consistent

### Expected Results

**✓ Passing Null Mode:**
- Model initializes and runs without errors
- All unit tests pass
- Output shapes are correct
- No performance degradation beyond minimal overhead

**✗ Failing Null Mode:**
If null mode fails, **do not proceed** to active mode. Fix issues first:
- Check tensor concatenation dimensions
- Verify rotary embedding application
- Inspect KV cache handling
- Review attention mask compatibility

---

## Phase 2: Active Mode Testing

### Objective

Validate that DRAI dynamics work correctly: attractors form, decay, and couple based on coherence.

### Configuration

Use `configs/duality_6B_active.json`:
```json
{
  "use_drai": true,
  "drai_mode": "active",
  "drai_max_attractors": 32,
  "drai_coherence_threshold": 0.85,
  "drai_decay_rate": 0.95,
  "drai_coupling_strength": 0.1
}
```

### Test Procedure

#### 2.1 Basic Activation Test

```python
import jax
import jax.numpy as jnp
from mesh_transformer import CausalTransformer
import json

# Load active mode config
with open("configs/duality_6B_active.json") as f:
    config = json.load(f)

model = CausalTransformer(config)
rng = jax.random.PRNGKey(42)

# Create input
dummy_input = jnp.zeros((1, 128), dtype=jnp.int32)
params = model.init(rng, dummy_input)

# Run forward pass
logits = model.apply(params, dummy_input)

print(f"Active mode output shape: {logits.shape}")
print("✓ Active mode forward pass successful")
```

**Success Criteria:**
- Model runs without errors
- Outputs are valid (no NaN/Inf)
- No shape mismatches

#### 2.2 Repeated Sequence Test

Test attractor formation on repeated input patterns:

```python
# Create repeated sequence
sequence_length = 64
repeated_token = 1234  # Arbitrary token ID

# Repeat the same token multiple times
repeated_input = jnp.full((1, sequence_length), repeated_token, dtype=jnp.int32)

# Run multiple forward passes
print("Running repeated sequence test...")
for i in range(5):
    logits = model.apply(params, repeated_input, rngs={'dropout': jax.random.PRNGKey(i)})
    print(f"  Pass {i+1}: output shape {logits.shape}")

print("✓ Repeated sequence test completed")
```

**Expected Behavior:**
- Model handles repeated patterns without crashes
- No exponential growth in activations
- Stable numerical behavior across passes

#### 2.3 Coherence Observation Test

Add instrumentation to observe coherence values:

```python
# Modify drai_resonance_layer.py temporarily to print coherence stats
# Or use JAX debugging to extract intermediate values

# Example (conceptual - requires code modification):
# In _compute_phase_coherence, add:
#   jax.debug.print("Coherence range: {min} to {max}",
#                   min=jnp.min(coherence), max=jnp.max(coherence))

# Run model and observe outputs
logits = model.apply(params, repeated_input)

# Expected console output (example):
# Coherence range: -0.15 to 0.92
# This shows some attractors are achieving high coherence
```

**Success Criteria:**
- Coherence values in range [-1, 1]
- Some coherence values exceed threshold (0.85)
- Coherence varies across different input sequences

#### 2.4 Attractor Strength Test

Verify that attractors strengthen when coherence exceeds threshold:

```python
# This requires instrumenting the code to extract attractor field state
# Or running in a debugger to inspect internal state

# Conceptual test:
# 1. Run model on repeated sequence
# 2. Extract attractor strengths at each step
# 3. Verify strengths increase for high-coherence attractors
# 4. Verify strengths decay for low-coherence attractors

# Expected pattern:
# Step 1: strengths = [0.0, 0.0, ..., 0.0]  (all zeros initially)
# Step 2: strengths = [0.05, 0.0, ..., 0.0]  (some formation)
# Step 3: strengths = [0.12, 0.03, ..., 0.0]  (strengthening + new)
# ...
# Step N: strengths converge to stable pattern
```

**Success Criteria:**
- Strengths start at 0.0
- Strengths increase for high-coherence patterns
- Strengths decay toward 0.0 when patterns stop appearing
- Strengths clipped to [0.0, 1.0] range

#### 2.5 Phase Momentum Test

Verify that phase momentum tracks directional updates:

```python
# Similar to attractor strength test
# Observe phase_momentum field evolution

# Expected behavior:
# - Momentum accumulates in direction of weighted queries
# - Momentum decays when patterns stop
# - Momentum doesn't explode (numerical stability)
```

**Success Criteria:**
- Momentum values remain bounded
- Momentum decays according to `decay_rate`
- Momentum updates couple with attractor updates

### Expected Results

**✓ Passing Active Mode:**
- Attractors form when coherence exceeds threshold
- Attractors decay when patterns stop appearing
- Coherence values are reasonable (not all -1 or all 1)
- Phase momentum tracks coupling dynamics
- No numerical instabilities (NaN, Inf, explosion)

**✗ Failing Active Mode:**
If active mode shows issues:
- **All coherence near zero:** Check query_to_phase projection initialization
- **Attractors don't form:** Lower coherence_threshold (try 0.7)
- **Attractors don't decay:** Verify decay_rate application
- **NaN/Inf values:** Check normalization denominators (add epsilon)
- **Coupling too strong:** Reduce coupling_strength (try 0.05)

---

## Phase 3: Integration Testing

### Objective

Validate that DRAI integrates correctly with the full transformer architecture:
- Rotary embeddings applied correctly
- KV caching works with extra head
- Attention masks don't exclude resonance head
- Gradients flow through DRAI layer

### Test Procedure

#### 3.1 Rotary Embedding Test

```python
# Verify rotary embeddings apply to resonance keys

# Check in layers.py __call__ method:
# - k_reson should be split into rotary and pass-through portions
# - Rotary portion should receive sincos embeddings
# - Recombined k_reson should have correct shape

# This is already implemented - verify it works:
def test_rotary_on_resonance_keys():
    # Create model with DRAI
    config = load_config("duality_6B_active.json")
    model = CausalTransformer(config)

    # Run forward pass
    dummy_input = jnp.zeros((2, 64), dtype=jnp.int32)
    rng = jax.random.PRNGKey(0)
    params = model.init(rng, dummy_input)
    logits = model.apply(params, dummy_input)

    # If this completes without shape errors, rotary embeddings work
    print("✓ Rotary embeddings applied successfully to resonance keys")

test_rotary_on_resonance_keys()
```

**Success Criteria:**
- No shape mismatches during rotary embedding application
- k_reson has rotary applied to first `d_rotary` dimensions
- Remaining dimensions pass through unchanged

#### 3.2 KV Caching Test

Verify that inference caching works with the extra resonance head:

```python
def test_kv_caching_with_drai():
    config = load_config("duality_6B_active.json")
    model = CausalTransformer(config)
    rng = jax.random.PRNGKey(0)

    # Initialize decode state
    initial_input = jnp.array([[1, 2, 3]], dtype=jnp.int32)  # [batch=1, seq=3]
    params = model.init(rng, initial_input)

    # Get initial decode state
    decode_state = model.get_init_decode_state(params, batch_size=1, seq_len=2048)

    # Check decode state shapes
    # Should have k_cache and v_cache with shape [batch, n_head+1, seq, d_head]
    print(f"Decode state keys: {decode_state.keys()}")

    # Run decode_once
    next_token = jnp.array([[4]], dtype=jnp.int32)
    logits, new_state = model.decode_once(params, decode_state, next_token)

    print(f"✓ KV caching works with DRAI (output shape: {logits.shape})")

test_kv_caching_with_drai()
```

**Success Criteria:**
- decode_state initializes correctly
- Cache shapes include resonance head dimension
- decode_once completes without errors
- Subsequent decode steps work correctly

#### 3.3 Attention Mask Compatibility Test

```python
def test_attention_mask_with_drai():
    config = load_config("duality_6B_active.json")
    model = CausalTransformer(config)
    rng = jax.random.PRNGKey(0)

    # Create input with padding
    input_with_padding = jnp.array([
        [1, 2, 3, 0, 0],  # Token 0 is padding
        [4, 5, 6, 7, 8]   # No padding
    ], dtype=jnp.int32)

    params = model.init(rng, input_with_padding)
    logits = model.apply(params, input_with_padding)

    # Verify output shape
    assert logits.shape == (2, 5, 50400)  # [batch, seq, vocab]

    print("✓ Attention masks compatible with DRAI")

test_attention_mask_with_drai()
```

**Success Criteria:**
- Masked positions handled correctly
- No errors with variable-length sequences
- Resonance head not masked out

#### 3.4 Gradient Flow Test

Verify that gradients can flow through the DRAI layer:

```python
def test_gradient_flow():
    config = load_config("duality_6B_active.json")
    model = CausalTransformer(config)
    rng = jax.random.PRNGKey(0)

    # Define loss function
    def loss_fn(params, inputs, targets):
        logits = model.apply(params, inputs)
        # Simple cross-entropy loss
        loss = jnp.mean((logits - targets)**2)
        return loss

    # Create dummy data
    inputs = jnp.array([[1, 2, 3]], dtype=jnp.int32)
    targets = jax.random.normal(rng, (1, 3, 50400))

    # Initialize params
    params = model.init(rng, inputs)

    # Compute gradients
    loss, grads = jax.value_and_grad(loss_fn)(params, inputs, targets)

    # Check DRAI gradients exist and are non-zero
    drai_grads = grads['params']['transformer']['layer_0']['attn']['drai_layer']

    assert 'query_to_phase' in drai_grads
    assert 'attractor_to_kv' in drai_grads

    print(f"✓ Gradients flow through DRAI layer")
    print(f"  query_to_phase gradient norm: {jnp.linalg.norm(drai_grads['query_to_phase']['w'])}")
    print(f"  attractor_to_kv gradient norm: {jnp.linalg.norm(drai_grads['attractor_to_kv']['w'])}")

test_gradient_flow()
```

**Success Criteria:**
- Gradients computed without errors
- DRAI parameters receive gradients
- Gradient magnitudes are reasonable (not zero, not exploding)

### Expected Results

**✓ Passing Integration:**
- Rotary embeddings work correctly
- KV caching includes resonance head
- Attention masks don't break
- Gradients flow through all parameters

**✗ Failing Integration:**
If integration tests fail, check:
- Tensor concatenation dimensions
- Cache state initialization
- Mask broadcasting
- Parameter registration in Haiku module tree

---

## Phase 4: Performance Benchmarking

### Objective

Measure computational overhead and memory usage of DRAI integration.

### Metrics to Track

1. **Forward Pass Time**
2. **Memory Consumption**
3. **Tokens per Second (Throughput)**
4. **Gradient Computation Time** (if training)

### Test Procedure

#### 4.1 Forward Pass Benchmark

```python
import time
import jax
import jax.numpy as jnp

def benchmark_forward_pass(config_path, num_runs=100):
    with open(config_path) as f:
        config = json.load(f)

    model = CausalTransformer(config)
    rng = jax.random.PRNGKey(0)

    # Warm-up
    dummy_input = jnp.zeros((4, 128), dtype=jnp.int32)
    params = model.init(rng, dummy_input)
    _ = model.apply(params, dummy_input)

    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = model.apply(params, dummy_input)
        jax.block_until_ready(_)  # Wait for computation
        times.append(time.time() - start)

    avg_time = np.mean(times)
    std_time = np.std(times)

    return avg_time, std_time

# Benchmark vanilla, null, and active modes
print("Benchmarking forward pass...")
vanilla_time, _ = benchmark_forward_pass("configs/6B.json")
null_time, _ = benchmark_forward_pass("configs/duality_6B_null.json")
active_time, _ = benchmark_forward_pass("configs/duality_6B_active.json")

print(f"Vanilla GPT-J:  {vanilla_time*1000:.2f} ms/batch")
print(f"DRAI Null Mode: {null_time*1000:.2f} ms/batch ({(null_time/vanilla_time-1)*100:.1f}% overhead)")
print(f"DRAI Active:    {active_time*1000:.2f} ms/batch ({(active_time/vanilla_time-1)*100:.1f}% overhead)")
```

**Expected Results:**
- Null mode: <5% overhead (minimal concatenation cost)
- Active mode: 15-30% overhead (coherence computation + coupling updates)
- **Acceptable:** <30% slowdown
- **Concerning:** >50% slowdown → investigate bottlenecks

#### 4.2 Memory Benchmark

```python
def measure_memory_usage(config_path):
    # Note: This requires TPU profiling or similar tools
    # Conceptual approach:

    # 1. Initialize model
    # 2. Run forward pass
    # 3. Capture memory snapshot (via JAX profiler or XLA tools)
    # 4. Report peak memory usage

    pass  # Implementation depends on available profiling tools

# Expected memory overhead per layer:
# - Attractors: 32 * 256 * 2 bytes = 16 KB (bfloat16)
# - Strengths: 32 * 4 bytes = 128 bytes (float32)
# - Momentum: 32 * 256 * 2 bytes = 16 KB (bfloat16)
# Total per layer: ~32 KB (negligible for 6B model)
```

**Expected Results:**
- Memory overhead per layer: ~32 KB
- Total for 28 layers: ~896 KB
- **Negligible** compared to model size (6B parameters ≈ 12 GB)

#### 4.3 Throughput Benchmark

```python
def benchmark_throughput(config_path, seq_len=128, batch_size=4, duration=60):
    """Measure tokens/second throughput."""
    # Initialize model
    # Run forward passes for `duration` seconds
    # Count total tokens processed
    # Return tokens/second

    pass  # Similar to forward pass benchmark but measure throughput
```

**Expected Results:**
- Throughput should decrease proportionally to forward pass overhead
- 20% forward pass overhead → ~20% throughput reduction
- Monitor to ensure acceptable for target use case

### Performance Targets

| Metric | Vanilla | Null Mode | Active Mode | Target |
|--------|---------|-----------|-------------|--------|
| Forward Pass | 100 ms | 103 ms | 120-130 ms | <150 ms |
| Memory Overhead | 0 KB | 0 KB | ~1 MB | <10 MB |
| Throughput | 100% | 97% | 75-85% | >70% |

---

## Phase 5: Long-Term Memory Evaluation

### Objective

Evaluate whether DRAI improves performance on tasks requiring long-term memory.

### Test Tasks

#### 5.1 Repeated Sequence Recall

**Task:** Model should recall patterns that appear repeatedly in context.

```python
# Create sequence with repeated pattern
pattern = [1, 2, 3, 4, 5]
sequence = []

# Repeat pattern 10 times with noise in between
for i in range(10):
    sequence.extend(pattern)
    sequence.extend([999, 1000, 1001])  # Noise tokens

# Convert to input
input_seq = jnp.array([sequence], dtype=jnp.int32)

# Run model
logits = model.apply(params, input_seq)

# Check if model predicts pattern correctly on later occurrences
# Compare predictions at positions 0-4 vs positions 80-84 (10th repetition)
```

**Expected Behavior:**
- DRAI should strengthen attractors for repeated pattern
- Prediction confidence should increase on later repetitions
- Compare with vanilla model (should show improvement)

#### 5.2 Long-Context Question Answering

**Task:** Answer questions about information early in context.

```python
# Example:
context = """
The capital of France is Paris. [... 1000 tokens of other information ...]
Question: What is the capital of France?
Answer:
"""

# Run model and check if it predicts "Paris"
# Compare DRAI vs vanilla model
```

**Expected Behavior:**
- DRAI may form attractors for important facts
- Should maintain better context awareness
- Measure accuracy on benchmark datasets (e.g., LongBench)

#### 5.3 Concept Reinforcement

**Task:** Track how the model's understanding of a concept evolves as it's mentioned repeatedly.

```python
# Introduce concept gradually:
# 1. "A frobnik is a device..."
# 2. [... other content ...]
# 3. "The frobnik can be used to..."
# 4. [... other content ...]
# 5. "When operating a frobnik, remember to..."

# Test model's ability to answer: "What is a frobnik used for?"

# DRAI should accumulate understanding across mentions
```

**Expected Behavior:**
- Attractor forms for novel concept
- Strengthens with each mention
- Better concept retention than vanilla model

### Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Recall Accuracy** | Correct predictions on repeated patterns | >5% improvement over vanilla |
| **Long-Context F1** | Performance on long-context QA | >3% improvement |
| **Perplexity** | Overall language modeling quality | Similar or better than vanilla |

**Note:** These are initial targets. Actual improvements depend on DRAI parameter tuning and training.

---

## Debugging Strategies

### Common Issues and Solutions

#### Issue 1: Shape Mismatches

**Symptom:** `TypeError: Shapes incompatible for concatenation`

**Debug Steps:**
1. Print tensor shapes before concatenation:
   ```python
   print(f"k shape: {k.shape}")
   print(f"k_reson shape: {k_reson.shape}")
   ```

2. Verify expected shapes:
   - k: `[batch, seq, n_head, d_head]`
   - k_reson: `[batch, seq, 1, d_head]`
   - concatenated: `[batch, seq, n_head+1, d_head]`

3. Check concatenation axis (should be axis=2)

**Solution:** Ensure DRAI output shape matches standard head shape except for head dimension.

#### Issue 2: NaN or Inf in Outputs

**Symptom:** Model produces NaN or Inf values

**Debug Steps:**
1. Check normalization denominators:
   ```python
   query_norm = query_phase / (jnp.linalg.norm(query_phase, axis=-1, keepdims=True) + 1e-8)
   ```
   Ensure epsilon is present.

2. Verify division operations:
   ```python
   weighted_query /= (jnp.sum(coherence_weights, axis=(0, 1), keepdims=True).T + 1e-8)
   ```

3. Check for exponential growth in attractor strengths:
   ```python
   updated_strengths = jnp.clip(updated_strengths, 0.0, 1.0)
   ```

**Solution:** Add epsilon to all divisions, clip unbounded values.

#### Issue 3: Attractors Not Forming

**Symptom:** All attractor strengths remain near zero

**Debug Steps:**
1. Print coherence statistics:
   ```python
   print(f"Coherence: min={jnp.min(coherence)}, max={jnp.max(coherence)}, mean={jnp.mean(coherence)}")
   ```

2. Check coherence threshold:
   ```python
   print(f"Threshold: {self.coherence_threshold}")
   print(f"Num above threshold: {jnp.sum(coherence > self.coherence_threshold)}")
   ```

3. Inspect query_to_phase weights:
   ```python
   print(f"Query projection weights: {params['query_to_phase']['w']}")
   ```

**Solution:**
- Lower coherence_threshold (try 0.7 or 0.75)
- Check query_to_phase initialization (may need larger stddev)
- Verify input queries are non-zero

#### Issue 4: Attractors Not Decaying

**Symptom:** Attractor strengths grow indefinitely

**Debug Steps:**
1. Verify decay_rate application:
   ```python
   decayed_strengths = strengths * self.decay_rate
   ```

2. Check formation bonus magnitude:
   ```python
   formation_bonus = high_coherence_mask.astype(jnp.float32) * 0.1
   ```

3. Ensure clipping happens:
   ```python
   updated_strengths = jnp.clip(decayed_strengths + formation_bonus, 0.0, 1.0)
   ```

**Solution:**
- Increase decay_rate (closer to 1.0 means slower decay)
- Reduce formation_bonus if growth is too fast
- Verify decay logic executes every forward pass

#### Issue 5: Gradients Vanishing or Exploding

**Symptom:** Training unstable, loss diverges

**Debug Steps:**
1. Check gradient norms:
   ```python
   for key, grad in grads.items():
       print(f"{key}: {jnp.linalg.norm(grad)}")
   ```

2. Verify coupling_strength is reasonable:
   ```python
   print(f"Coupling strength: {self.coupling_strength}")
   ```

3. Inspect attractor update magnitudes:
   ```python
   print(f"Coupling update norm: {jnp.linalg.norm(coupling_update)}")
   ```

**Solution:**
- Reduce coupling_strength (try 0.05 or 0.01)
- Add gradient clipping to training loop
- Use gradient accumulation for stability

---

## Expected Behaviors

### Null Mode

| Aspect | Expected Behavior |
|--------|-------------------|
| **Initialization** | Model initializes without errors |
| **Forward Pass** | Completes successfully, returns correct shapes |
| **Outputs** | Logits in valid range, no NaN/Inf |
| **Performance** | <5% overhead compared to vanilla |
| **Attention Weights** | Resonance head has near-zero weight (since K/V are zeros) |

### Active Mode

| Aspect | Expected Behavior |
|--------|-------------------|
| **Initialization** | DRAI layer initializes attractor field |
| **Coherence** | Values in [-1, 1], some exceed threshold |
| **Attractor Formation** | Strengths increase for high-coherence patterns |
| **Attractor Decay** | Strengths decrease when patterns stop |
| **Phase Momentum** | Tracks directional coupling, bounded values |
| **Outputs** | Valid logits, potentially different from vanilla |
| **Performance** | 15-30% overhead due to DRAI computations |
| **Attention Weights** | Resonance head receives some non-zero weight |

### Integration Behavior

| Aspect | Expected Behavior |
|--------|-------------------|
| **Rotary Embeddings** | Applied correctly to first d_rotary dimensions of k_reson |
| **KV Caching** | Cache includes resonance head, shapes updated correctly |
| **Attention Masks** | Masks don't exclude resonance head |
| **Gradients** | Flow through DRAI parameters during training |
| **Multi-Layer** | Each layer maintains independent attractor field |

---

## Troubleshooting Guide

### Quick Diagnostic Checklist

**If model doesn't initialize:**
- [ ] Check config file syntax (valid JSON)
- [ ] Verify DRAI parameters are present
- [ ] Check Haiku module registration
- [ ] Inspect parameter tree structure

**If forward pass fails:**
- [ ] Run null mode first to isolate issue
- [ ] Check tensor shapes at concatenation point
- [ ] Verify rotary embedding application
- [ ] Inspect KV cache handling

**If outputs are wrong:**
- [ ] Compare null mode vs vanilla (should be similar)
- [ ] Check for NaN/Inf in intermediate values
- [ ] Verify attention weight distribution
- [ ] Inspect DRAI outputs (k_reson, v_reson)

**If performance is poor:**
- [ ] Profile forward pass to find bottlenecks
- [ ] Check if coherence computation is optimized
- [ ] Verify no unnecessary copies or allocations
- [ ] Consider reducing max_attractors

**If attractors behave incorrectly:**
- [ ] Print coherence statistics
- [ ] Adjust coherence_threshold
- [ ] Tune decay_rate and coupling_strength
- [ ] Verify formation logic executes

### Getting Help

If issues persist after troubleshooting:

1. **Check Documentation:**
   - `DRAI_V09_IMPLEMENTATION.md` for implementation details
   - `GPT-J_ATTENTION_ANALYSIS.md` for tensor shapes
   - `INTEGRATION_SUMMARY.md` for integration overview

2. **Review Code:**
   - `drai_resonance_layer.py` for DRAI logic
   - `layers.py` for integration points
   - `test_drai_resonance_layer.py` for test examples

3. **Consult References:**
   - DRAI v0.9 Whitepaper for theoretical foundation
   - JAX documentation for framework-specific issues
   - Haiku documentation for module construction

---

## Testing Checklist

Use this checklist to track testing progress:

### Phase 1: Null Mode
- [ ] Unit tests pass
- [ ] Model initializes
- [ ] Forward pass works
- [ ] Output shapes correct
- [ ] Performance acceptable

### Phase 2: Active Mode
- [ ] Model runs without errors
- [ ] Coherence values reasonable
- [ ] Attractors form
- [ ] Attractors decay
- [ ] No numerical instabilities

### Phase 3: Integration
- [ ] Rotary embeddings work
- [ ] KV caching works
- [ ] Attention masks compatible
- [ ] Gradients flow correctly

### Phase 4: Performance
- [ ] Forward pass benchmarked
- [ ] Memory usage measured
- [ ] Throughput acceptable
- [ ] Overhead within targets

### Phase 5: Memory Tasks
- [ ] Repeated sequence recall tested
- [ ] Long-context QA evaluated
- [ ] Concept reinforcement assessed
- [ ] Improvements documented

---

## Next Steps After Testing

Once all test phases pass:

1. **Parameter Tuning:** Experiment with different configurations
   - Vary coherence_threshold (0.75, 0.85, 0.90)
   - Adjust decay_rate (0.90, 0.95, 0.98)
   - Test coupling_strength (0.05, 0.1, 0.2)

2. **Fine-Tuning:** Train on tasks requiring long-term memory
   - Prepare training datasets
   - Configure training hyperparameters
   - Monitor attractor evolution during training

3. **Benchmarking:** Evaluate on standard benchmarks
   - Language modeling perplexity
   - Long-context understanding
   - Reasoning tasks

4. **Documentation:** Record findings and observations
   - Update configuration recommendations
   - Document emergent behaviors
   - Note any unexpected results

5. **Iteration:** Refine based on results
   - Implement upgrades toward full DRAI v0.9
   - Explore alternative coherence functions
   - Experiment with persistent attractors

---

**End of TESTING_GUIDE.md**

*This guide should be updated as testing reveals new insights and best practices.*
