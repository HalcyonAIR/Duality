# GPT-J Attention Mechanism Analysis
**Date:** 2025-11-18
**Repository:** mesh-transformer-jax (GPT-J 6B)
**Purpose:** Understanding the attention architecture for DRAI integration

---

## Architecture Overview

GPT-J uses JAX/Haiku with two implementations:
1. **TransformerLayerShard** (original, lines 229-367)
2. **TransformerLayerShardV2** (optimized, lines 370-542) ← **Primary target**

### Why V2?
- Combines input/output projections into single matmul
- O(1) compile time via `jax.lax.scan`
- More efficient sharding strategy
- Used in production (CausalTransformerV2)

---

## TransformerLayerShardV2 Breakdown

### Key Components

**File:** `mesh_transformer/layers.py`

**Class:** `TransformerLayerShardV2` (lines 370-542)

### Configuration Parameters
```python
self.dim = config["d_model"]         # Model hidden dimension (e.g., 4096)
self.n_head = config["n_heads"]      # Number of attention heads (e.g., 16)
self.d_head = config["d_head"]       # Dimension per head (e.g., 256)
self.d_rotary = config["pe_rotary_dims"]  # Rotary embedding dims (e.g., 64)
self.mp_num = thread_resources.env.shape['mp']  # Model parallel shards
```

### Data Flow

#### 1. Input Projection (lines 434-451)
**Method:** `input(self, x)`

**Input Shape:** `[batch, seq, dim]`

```python
projected = self.input_proj(x)  # Linear: dim -> (d_head * n_head * 3 + dim * 8)
# Split into Q, K, V, and feedforward
q, v, k, ff = jnp.split(mp_split, [local_dim, local_dim * 2, local_dim * 3], axis=-1)
```

**Output Shapes:**
- `q`: `[batch, seq, n_head, d_head]`
- `k`: `[batch, seq, n_head, d_head]`
- `v`: `[batch, seq, n_head, d_head]`
- `ff`: `[batch, seq, mp, dim*8//mp]` (for GLU)

**Key Insight:** Q/K/V are extracted from a **single large projection**, not separate Q/K/V linear layers.

#### 2. Self-Attention (lines 384-423)
**Method:** `self_attn(self, q, v, k, attn_bias)`

**Step-by-Step:**

**2a. Apply Rotary Embeddings (lines 385-398)**
```python
# Split into rotary and non-rotary parts
k_rot = k[:, :, :, :self.d_rotary]  # First 64 dims
k_pass = k[:, :, :, self.d_rotary:]  # Remaining dims

q_rot = q[:, :, :, :self.d_rotary]
q_pass = q[:, :, :, self.d_rotary:]

# Apply rotary embeddings
sincos = fixed_pos_embedding(k_rot, seq_dim=1)
q_rot = apply_rotary_pos_emb_v2(q_rot, sincos)
k_rot = apply_rotary_pos_emb_v2(k_rot, sincos)

# Concatenate back
k = jnp.concatenate([k_rot, k_pass], axis=-1)
q = jnp.concatenate([q_rot, q_pass], axis=-1)
```

**2b. Attention Computation (lines 403-413)**
```python
# Compute attention logits: Q @ K^T
attention_logits = jnp.einsum("bthd,bThd->bhtT", q, k)
# Shape: [batch, heads, seq_query, seq_key]

# Scale by sqrt(d_head)
sqrt_key_size = np.sqrt(self.d_head).astype(k.dtype)
attention_logits = attention_logits / sqrt_key_size

# Add bias (causal mask + positional bias)
attention_logits += attn_bias

# Softmax
attention_weights = jax.nn.softmax(attention_logits)
```

**2c. Apply Attention to Values (lines 416-423)**
```python
# Weighted sum of values
attention_vec = jnp.einsum("bhtT,bThd->bthd", attention_weights, v)
# Shape: [batch, seq, heads, d_head]

# Reshape for output projection
attention_vec = attention_vec.reshape(sharded_attn_vec.shape[:2] + (self.mp_num, -1))
# Final shape: [batch, seq, mp, dim//mp]
```

#### 3. Forward Pass (lines 462-482)
**Method:** `__call__(self, x, attn_bias)`

```python
x = self.norm(x)  # LayerNorm
q, v, k, ff = self.input(x)  # Get Q/K/V and FF

# Create causal mask
seq_len = x.shape[1]
causal_mask = np.tril(np.ones((seq_len, seq_len)))[None, :, :]
bias = -1e10 * (1. - causal_mask)
bias += attn_bias  # Add positional bias

attn_out = self.self_attn(q, v, k, bias)
ff_out = self.glu(ff)  # Gated Linear Unit

return self.output(attn_out, ff_out)  # Combine and project
```

---

## Tensor Shapes Summary

| Stage | Variable | Shape | Notes |
|-------|----------|-------|-------|
| Input | `x` | `[batch, seq, dim]` | After embedding |
| After Norm | `x` | `[batch, seq, dim]` | Unchanged |
| After Projection | `q, k, v` | `[batch, seq, n_head, d_head]` | Split into heads |
| After Rotary | `q, k` | `[batch, seq, n_head, d_head]` | Only first d_rotary dims rotated |
| Attention Logits | `attention_logits` | `[batch, n_head, seq, seq]` | Q @ K^T |
| Attention Weights | `attention_weights` | `[batch, n_head, seq, seq]` | After softmax |
| Attention Output | `attention_vec` | `[batch, seq, n_head, d_head]` | Weighted values |
| Final Output | `attn_out` | `[batch, seq, mp, dim//mp]` | After reshaping |

---

## KV Caching (Inference)

**Method:** `decode_once(self, decode_state, x, attn_bias)` (lines 491-518)

**State Structure:**
```python
decode_state = {
    "k": jnp.array,  # [batch, seq_cached, n_head, d_head]
    "v": jnp.array,  # [batch, seq_cached, n_head, d_head]
    "tokens_decoded": uint32  # Number of tokens processed
}
```

**Update Process:**
```python
# Append new k/v to cache
v = jnp.concatenate((decode_state["v"], v), axis=1)[1:]
k = jnp.concatenate((decode_state["k"], k), axis=1)[1:]
```

**Implication for DRAI:** Our resonance head K/V must also be cached!

---

## DRAI Integration Points

### Option 1: Post-QKV Extraction (Recommended)
**Location:** After line 466 in `__call__` method

```python
q, v, k, ff = self.input(x)  # Existing code

# NEW: Generate resonance K/V
k_reson, v_reson = self.drai_layer(q, k, v)  # [batch, seq, 1, d_head]

# NEW: Concatenate along head dimension
k = jnp.concatenate([k, k_reson], axis=2)  # [batch, seq, n_head+1, d_head]
v = jnp.concatenate([v, v_reson], axis=2)

# Continue with existing attention
attn_out = self.self_attn(q, v, k, bias)
```

**Advantages:**
- Clean injection point
- Rotary embeddings already applied to standard K
- Can apply rotary to k_reson separately
- Natural integration with existing flow

### Option 2: Inside self_attn
**Location:** After line 398 in `self_attn` method

**Advantages:**
- Direct access to rotary-processed K/V
- Can participate in rotary embedding application

**Disadvantages:**
- More invasive modification
- Harder to maintain

---

## Critical Observations

### 1. Rotary Embeddings are Partial
- Only first `d_rotary` dimensions (e.g., 64 out of 256) are rotated
- Remaining dimensions pass through unchanged
- **DRAI K must also apply rotary to be positionally aware**

### 2. Attention Bias Structure
```python
bias = -1e10 * (1. - causal_mask)  # Causal masking
bias += attn_bias  # Positional embeddings (if using T5-style)
```
- Shape: `[batch, 1 or n_head, seq, seq]` or broadcastable
- **DRAI head must not be masked out**

### 3. Model Parallelism
- Q/K/V are sharded across `mp` devices
- Sharding strategy: `P("dp", None, "mp", None)`
- **DRAI tensors must follow same sharding**

### 4. bf16 Precision
- All computations use bfloat16 for efficiency
- **DRAI should match this precision**

---

## Injection Strategy

### Minimal Change Approach

**1. Add DRAI Module to Layer**
```python
class TransformerLayerShardV2(hk.Module):
    def __init__(self, config, name=None, init_scale=1.):
        # ... existing code ...

        # NEW: Initialize DRAI resonance layer
        if config.get("use_drai", False):
            self.drai_layer = DraiResonanceLayer(
                d_model=self.dim,
                d_head=self.d_head,
                d_rotary=self.d_rotary
            )
        else:
            self.drai_layer = None
```

**2. Modify Forward Pass**
```python
def __call__(self, x, attn_bias):
    x = self.norm(x)
    q, v, k, ff = self.input(x)

    # NEW: DRAI injection
    if self.drai_layer is not None:
        k_reson, v_reson = self.drai_layer(q)
        k = jnp.concatenate([k, k_reson], axis=2)
        v = jnp.concatenate([v, v_reson], axis=2)

    # ... rest of existing code ...
```

**3. Update decode_once for KV Caching**
```python
def decode_once(self, decode_state, x, attn_bias):
    # ... existing code up to line 496 ...

    if self.drai_layer is not None:
        k_reson, v_reson = self.drai_layer(q)
        k = jnp.concatenate([k, k_reson], axis=2)
        v = jnp.concatenate([v, v_reson], axis=2)

    # Existing cache update
    v = jnp.concatenate((decode_state["v"], v), axis=1)[1:]
    k = jnp.concatenate((decode_state["k"], k), axis=1)[1:]
    # ... rest ...
```

---

## Next Steps (Phase C: Build DRAI Module)

### DRAI Module Requirements

**Input:** Query tensor `[batch, seq, n_head, d_head]`

**Output:**
- `k_reson`: `[batch, seq, 1, d_head]`
- `v_reson`: `[batch, seq, 1, d_head]`

**Must Handle:**
1. **State Management:** Accumulate patterns across forward passes
2. **Attractor Formation:** Detect recurring latent geometries
3. **Decay:** Old attractors must fade
4. **Rotary Compatibility:** Apply rotary embeddings to k_reson
5. **Sharding:** Match `P("dp", None, "mp", None)` strategy
6. **bf16 Precision:** Match model dtype

---

## File Locations

**Attention Implementation:**
- `mesh_transformer/layers.py:370-542` (TransformerLayerShardV2)
- `mesh_transformer/layers.py:229-367` (TransformerLayerShard - legacy)

**Rotary Embeddings:**
- `mesh_transformer/layers.py:128-162` (fixed_pos_embedding, apply_rotary_pos_emb_v2)

**Main Transformer:**
- `mesh_transformer/transformer_shard.py:344-737` (CausalTransformerV2)

---

## Conclusion

GPT-J's attention mechanism is well-structured and **highly amenable** to DRAI integration. The post-QKV extraction point (after line 466) provides a clean, minimal-change injection strategy. The key challenge is implementing the DRAI module with proper state management and ensuring compatibility with rotary embeddings, KV caching, and model parallelism.

**Recommended Next Action:** Build standalone DRAI module with the correct interface, then integrate at line 466.
