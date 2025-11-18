# Models

This directory stores references and documentation for external open‑source models used in the Duality project. We do not commit model weights or large datasets here; instead, we describe where to obtain them and how to integrate them.

**Note:** Model repositories are **not tracked** in the main Duality repo. They are cloned separately and maintained with their own git history. See setup instructions below.

---

## Target Models

### **GPT-J 6B** (Primary Integration Target)

- **Repository:** [kingoflolz/mesh-transformer-jax](https://github.com/kingoflolz/mesh-transformer-jax)
- **Weights:** Available on Hugging Face at `EleutherAI/gpt-j-6B`
- **Advantages:** Smaller size for rapid prototyping; permissive license; accessible attention code
- **Status:** ✅ DRAI Integration Complete (see below)

### **GPT-NeoX-20B** (Future Target)

- **Repository:** [EleutherAI/gpt-neox](https://github.com/EleutherAI/gpt-neox)
- **Weights:** Available on Hugging Face at `EleutherAI/gpt-neox-20b`
- **Advantages:** Full‑featured transformer architecture with modular attention; open weights
- **Status:** Planned for future integration

---

## Setup Instructions

### Clone GPT-J with DRAI Integration

The DRAI-integrated GPT-J fork lives in `models/gpt-j-duality/`:

```bash
cd models/
git clone https://github.com/kingoflolz/mesh-transformer-jax.git gpt-j-duality
cd gpt-j-duality
git checkout -b duality-integration
```

**DRAI Integration Files:**
- `mesh_transformer/drai_resonance_layer.py` - DRAI module
- `mesh_transformer/layers.py` - Modified attention (TransformerLayerShardV2)
- `tests/test_drai_resonance_layer.py` - Unit tests
- `configs/duality_6B_null.json` - Null mode config
- `configs/duality_6B_active.json` - Active mode config

**Documentation:**
- See `docs/GPT-J_ATTENTION_ANALYSIS.md` for technical details
- See `docs/INTEGRATION_SUMMARY.md` for complete integration guide

### Clone GPT-NeoX (Future)

```bash
cd models/
git clone https://github.com/EleutherAI/gpt-neox.git
cd gpt-neox
git checkout -b duality-mode
```

---

## Working with Models

### General Workflow

1. **Clone model repository** into `models/` directory (not tracked by main repo)
2. **Create feature branch** for DRAI modifications (e.g., `duality-integration`)
3. **Download weights** separately using Git LFS and Hugging Face
4. **Implement DRAI integration** following design documents
5. **Test thoroughly** with unit tests and integration tests
6. **Maintain separate git history** for the model fork

### Model Weight Management

- Download pretrained weights using `git-lfs` and Hugging Face Hub
- **Do not commit** weight files to any repository
- Store weights in model-specific directories (e.g., `gpt-j-duality/checkpoints/`)
- Convert to GGUF format for Ollama serving if needed

### DRAI Integration Pattern

All model integrations follow the same pattern:

1. **Identify attention injection point** (usually post-QKV extraction)
2. **Create DRAI resonance module** matching model's tensor format
3. **Modify attention forward pass** to concatenate DRAI K/V
4. **Update inference methods** (KV caching, decode states)
5. **Apply rotary embeddings** to DRAI keys if model uses them
6. **Add configuration options** for enabling/disabling DRAI

---

## Current Integration Status

| Model | Status | Branch | Config | Docs |
|-------|--------|--------|--------|------|
| GPT-J 6B | ✅ Complete | `duality-integration` | `configs/duality_6B_*.json` | `docs/GPT-J_ATTENTION_ANALYSIS.md` |
| GPT-NeoX 20B | 🔜 Planned | TBD | TBD | `DESIGN.md`, `INSERTION_POINTS.md` |

---

## External Resources

- **GPT-J Weights:** https://huggingface.co/EleutherAI/gpt-j-6B
- **GPT-NeoX Weights:** https://huggingface.co/EleutherAI/gpt-neox-20b
- **Mermaid Diagrams:** See `../Diagrams` for architecture visualizations
- **Design Documents:** See `../DESIGN.md` and `../INSERTION_POINTS.md`

---

This README will evolve as we integrate additional models and document the integration process.
