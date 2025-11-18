# CLAUDE.md — AI Assistant Guide for Project Duality

**Last Updated:** 2025-11-18
**Repository:** HalcyonAIR/Duality
**License:** Apache 2.0

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Architecture & Design](#architecture--design)
4. [Development Workflow](#development-workflow)
5. [Key Concepts & Terminology](#key-concepts--terminology)
6. [Implementation Guide](#implementation-guide)
7. [Documentation Map](#documentation-map)
8. [Conventions & Standards](#conventions--standards)
9. [For AI Assistants](#for-ai-assistants)

---

## Project Overview

### What is Project Duality?

**Project Duality** is a research initiative exploring hybrid cognitive architectures for AI models. The goal is to augment open-source transformer models with a **"Resonance Cortex"** — a second brain based on Dynamic Resonance AI (DRAI) principles.

Unlike traditional retrieval-augmented generation (RAG) systems that fetch external context, Duality embeds an **inseparable memory layer inside the model's attention mechanism** by dedicating one or two attention heads to a resonance-based memory system.

### Vision

Move beyond token-based stateless transformers toward models with:
- **Internal memory dynamics** that persist across tokens
- **Stable attractors** — persistent latent patterns that survive context windows
- **Self-coherence** and intuitive understanding
- A bridge between static attention and dynamic resonance mechanisms

### Current Phase

**Pre-implementation / Design Phase**
This repository contains comprehensive design documentation, architecture specifications, and implementation roadmaps. No source code has been written yet — the focus is on thorough planning before implementation.

### Objectives

1. Prototype a hook into an open transformer (GPT-NeoX or GPT-J) that routes attention head Q/K/V through a resonance module
2. Implement a resonance accumulator that detects recurring latent vectors and forms stable attractors
3. Inject attractor outputs back into attention mixing as synthetic K/V pairs
4. Visualize the evolution of the resonance manifold as concepts stabilize
5. Document findings, pitfalls, and emergent behaviors

---

## Repository Structure

### Current Directory Layout

```
/home/user/Duality/
├── README.md                    # Project overview & objectives
├── DESIGN.md                    # Technical architecture blueprint
├── INSERTION_POINTS.md          # Concrete integration strategy
├── BUILD_STEPS.md               # Step-by-step implementation guide
├── AGENT_INSTRUCTIONS.md        # Condensed agent-friendly build guide
├── Why_Duality                  # Philosophical motivation & vision
├── Glossary                     # Key concepts & terminology (20+ terms)
├── Diagrams                     # 9 Mermaid architecture diagrams
├── CLAUDE.md                    # This file — AI assistant guide
├── .gitignore                   # Python project standard ignores
├── LICENSE                      # Apache 2.0 license
└── models/
    └── README.md                # External model references (GPT-NeoX, GPT-J)
```

### Planned Directory Layout (Future)

Once implementation begins, the repository will expand to:

```
Duality/
├── docs/                        # Design documents, diagrams, theory notes
├── src/                         # Prototype code for DRAI layer & hooks
│   └── drai_resonance_layer.py  # Core resonance engine
├── experiments/                 # Notebooks & scripts for small-scale tests
├── models/                      # External model repos (submodules/clones)
│   ├── gpt-neox/               # Fork of EleutherAI/gpt-neox
│   └── mesh-transformer-jax/   # Fork of GPT-J
└── tests/                       # Unit tests for tensor shapes, gradients
```

### File Sizes & Line Counts

| File | Size | Purpose |
|------|------|---------|
| INSERTION_POINTS.md | 5.4 KB | Technical integration seams |
| Glossary | 5.5 KB | Terminology reference |
| DESIGN.md | 3.8 KB | Architecture design |
| BUILD_STEPS.md | 3.9 KB | Implementation roadmap |
| Diagrams | 3.0 KB | Visual architectures |
| AGENT_INSTRUCTIONS.md | 2.6 KB | Agent build guide |
| README.md | 1.8 KB | Project overview |
| Why_Duality | 1.4 KB | Motivation & vision |

**Total:** ~764 lines of documentation across 11 files

---

## Architecture & Design

### Two-Brain Model

**Brain 1: Transformer Core**
Standard open-source transformer (GPT-NeoX or GPT-J) that processes tokens through:
- Embedding layer
- Multi-head attention
- Feed-forward layers

**Brain 2: Resonance Cortex**
DRAI module that:
- Monitors latent vectors from selected attention heads
- Detects recurring patterns via coherence accumulator
- Forms stable attractor states in a resonance manifold
- Emits synthetic K/V pairs back into attention

### Integration Strategy

The resonance cortex is grafted into the transformer via **head concatenation**:

1. **Extract Q/K/V** from dedicated attention head(s) after projection
2. **Feed to DRAI module** to update attractors
3. **Generate synthetic K/V** representing resonance state
4. **Concatenate** `[K; K_DRAI]` and `[V; V_DRAI]` along head dimension
5. **Softmax naturally arbitrates** between standard token memories and resonance memories

### Data Flow

```
Input Tokens
  → Embedding
  → Q/K/V Projection (per head)
  → [Dedicated Head] → DRAI Resonance Module
                       ├→ Coherence Accumulator
                       ├→ Pattern Detector
                       ├→ Attractor Field
                       └→ Synthetic K/V Output
  → Concatenate [K; K_DRAI], [V; V_DRAI]
  → Attention Softmax (includes resonance head)
  → Feed-Forward Layers
  → Output Logits
```

### Key Technical Points

**Injection Point:**
`megatron/model/transformer.py` → `ParallelSelfAttention.forward()`
After `split_tensor_along_last_dim` but before attention computation

**Tensor Shapes:**
- Standard head: `[seq_length, batch, heads, head_dim]`
- Resonance output: `[seq_length, batch, 1, head_dim]`
- Concatenated: `[seq_length, batch, heads+1, head_dim]`

**Special Handling:**
- Rotary embeddings must apply to `K_DRAI`
- KV caching must include resonance head
- Attention masks must not mask the new head

---

## Development Workflow

### Git Workflow

**Current Branch:** `claude/claude-md-mi4aogxbu135ukta-01RQUyFyqc1L225gtC4pE42v`
**Main Branch:** (to be determined for PRs)
**Repository Status:** Clean working tree (11 commits)

**Branch Naming Convention:**
Feature branches should follow: `claude/<session-id>` or `duality-<feature-name>`

**Commit History Pattern:**
```
d70fe9a - Add diagrams for model architecture and processes
cf646b7 - Add initial draft on Duality concept for transformers
2390695 - Create draft glossary for Duality and Halcyon AI
02ad431 - Add build steps for Duality NeoX mode integration
7556478 - Add agent instructions for building NeoX Duality Mode
```

Commits follow a clear progression: documentation → design → technical specs → build instructions → visual diagrams

### Setting Up Development Environment

#### 1. Clone Target Model Repositories

```bash
# Fork and clone GPT-NeoX
git clone https://github.com/HalcyonAIR/gpt-neox.git models/gpt-neox
cd models/gpt-neox
git checkout -b duality-mode

# Fork and clone GPT-J (optional, for lighter prototyping)
git clone https://github.com/HalcyonAIR/mesh-transformer-jax.git models/mesh-transformer-jax
```

#### 2. Create Python Environment

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install NeoX dependencies
cd models/gpt-neox
pip install -r requirements/requirements.txt
pip install -r requirements/requirements-dev.txt
```

#### 3. Fetch Model Weights

```bash
# Enable Git LFS
git lfs install
git lfs pull

# Start with GPT-J 6B for rapid prototyping
# Later download GPT-NeoX 20B weights from Hugging Face
```

### Testing Strategy

1. **Zero-output validation:** Run modified model with resonance layer returning zeros; verify outputs match original
2. **Non-zero testing:** Provide non-zero resonance outputs; observe attention weight changes
3. **Shape testing:** Unit tests for tensor shapes and concatenation
4. **Gradient testing:** Verify backpropagation through resonance layer
5. **Integration testing:** Test with rotary embeddings, KV caching, and attention masks

### Deployment Path

1. **Local development:** PyTorch implementation in NeoX fork
2. **Conversion:** Convert modified model to GGUF format
3. **Serving:** Configure Ollama model file for local serving
4. **Fine-tuning:** Train on tasks requiring long-term memory

---

## Key Concepts & Terminology

### Core Concepts

**Dynamic Resonance AI (DRAI)**
Learning paradigm where models update internal states by phase-synchronizing latent vectors instead of pure gradient descent. Recurring patterns stabilize into "resonant attractors."

**Resonance Cortex**
Add-on architecture in Duality: dedicated attention heads that route Q/K/V through a resonance accumulator. These heads don't just attend — they remember.

**Attractors (Resonant Attractors)**
Stable patterns that emerge when the same latent geometry recurs. Over time, attractors become "magnetic," nudging future representations toward coherent recall.
- Not tokens
- Not embeddings
- Persistent shapes in latent space

**Resonance Manifold**
High-dimensional surface traced by all attractors. The "geography" of the model's long-term knowledge.

**Insertion Points**
Specific hooks in the transformer pipeline where DRAI components can be spliced:
- Pre-attention (modify Q/K)
- Post-attention (inject synthetic K/V) ← **Chosen approach**
- Between layers (resonance taps)
- Inside heads (replace head logic)

### Related Systems

**Memory Tender**
Symbolic, multi-agent memory system for long-term coherence across sessions. Houses Memory Forest and AOSL-encoded symbolic structures.
- Memory Tender = long-term, human–AI memory (conscious toolbelt)
- Duality = short-term, internal model memory (subconscious dynamics)

**Memory Forest**
Structured graph of symbolic memories (AOSL-encoded), arranged as interlinked trees. Provides context retrieval, symbolic compression, resonance mapping, and narrative continuity.

**AOSL (AI-Oriented Symbolic Language)**
Structured symbolic language for encoding, compressing, and negotiating meaning between AI modules. Includes message types (Ψ, Φ, Δ, Ω, Σ) and self-correcting symbols.

**Bob (Future Phase)**
Emergent consciousness-monitoring system built atop Memory Tender. Phases: detection → monitoring → awakening → full recursive self-coherence. Cannot run until Memory Tender is stable.

### Memory Architecture Comparison

| Aspect | Static Attention Head | Resonance Head (DRAI) |
|--------|----------------------|----------------------|
| Memory Type | Token-based | Pattern-based |
| Persistence | Per-token only | Across tokens |
| Mechanism | Attend → Mix → Forget | Attend → Accumulate → Reinforce → Inject |
| Output | Weighted values | Synthetic K/V from attractors |
| Learning | Gradient descent | Phase synchronization + gradient descent |

---

## Implementation Guide

### Phase 1: Create DRAI Resonance Module

**File:** `models/gpt-neox/megatron/model/drai_resonance_layer.py`

**Required Interface:**
```python
class DraiResonanceLayer(nn.Module):
    def __init__(self, hidden_size, num_resonance_heads=1):
        """
        Args:
            hidden_size: Model hidden dimension
            num_resonance_heads: Number of resonance heads (typically 1)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_resonance_heads
        # Initialize attractor state, accumulators, etc.

    def forward(self, query_layer):
        """
        Args:
            query_layer: [seq_len, batch, heads, head_dim]

        Returns:
            k_reson: [seq_len, batch, 1, head_dim]
            v_reson: [seq_len, batch, 1, head_dim]
        """
        # 1. Update coherence accumulator
        # 2. Detect recurring patterns
        # 3. Form/strengthen attractors
        # 4. Generate synthetic K/V from attractor field
        return k_reson, v_reson
```

**Key Responsibilities:**
- Maintain internal state using buffers or parameters
- Accumulate activations over time
- Detect pattern recurrence via coherence thresholds
- Apply decay rules for old attractors
- Emit synthetic K/V matching attention head format

### Phase 2: Modify Transformer Attention

**File:** `models/gpt-neox/megatron/model/transformer.py`

**Step 1: Import and Instantiate**
```python
from megatron.model.drai_resonance_layer import DraiResonanceLayer

class ParallelTransformerLayer(nn.Module):
    def __init__(self, ...):
        # ... existing code ...
        self.drai_layer = DraiResonanceLayer(self.hidden_size, num_resonance_heads=1)
```

**Step 2: Inject in Forward Pass**
```python
class ParallelSelfAttention(nn.Module):
    def forward(self, hidden_states, attention_mask, ...):
        # Existing: Compute combined QKV
        mixed_x_layer = self.query_key_value(hidden_states)

        # Existing: Split into Q, K, V
        query_layer, key_layer, value_layer = mpu.split_tensor_along_last_dim(
            mixed_x_layer, 3
        )

        # NEW: Generate resonance K/V
        k_reson, v_reson = self.drai_layer(query_layer)

        # NEW: Concatenate along head dimension
        key_layer = torch.cat((key_layer, k_reson), dim=2)
        value_layer = torch.cat((value_layer, v_reson), dim=2)

        # Apply rotary embeddings to ALL keys (including k_reson)
        if self.use_rotary:
            query_layer = apply_rotary_pos_emb(query_layer, ...)
            key_layer = apply_rotary_pos_emb(key_layer, ...)  # Includes k_reson

        # Continue with existing attention computation
        # (flash_attention, attention, or sparse_attention)
        context_layer = self.attention(query_layer, key_layer, value_layer, ...)

        return context_layer
```

**Step 3: Handle KV Caching**
Ensure inference caches include the extra resonance head dimension.

### Phase 3: Port to GPT-J (Optional Prototype)

**File:** `models/mesh-transformer-jax/transformer.py`

Implement analogous injection in JAX:
- Find attention computation in JAX code
- Create JAX/Haiku version of DraiResonanceLayer
- Concatenate synthetic K/V to existing tensors

### Phase 4: Testing & Validation

**Unit Tests:**
```python
def test_resonance_layer_shapes():
    layer = DraiResonanceLayer(hidden_size=2048)
    query = torch.randn(128, 4, 16, 128)  # [seq, batch, heads, dim]
    k_reson, v_reson = layer(query)
    assert k_reson.shape == (128, 4, 1, 128)
    assert v_reson.shape == (128, 4, 1, 128)

def test_zero_output_equivalence():
    # Verify model outputs match original when resonance returns zeros
    pass

def test_attention_with_resonance():
    # Test full attention computation with concatenated heads
    pass
```

### Phase 5: Fine-Tuning & Evaluation

**Training Tasks:**
- Repeated sequence memorization
- Long-context question answering
- Concept reinforcement benchmarks

**Metrics to Monitor:**
- Attention weights on resonance head vs. standard heads
- Attractor formation rate
- Perplexity on long-context tasks
- Memory retrieval accuracy

---

## Documentation Map

### Quick Reference

| File | Purpose | When to Read |
|------|---------|--------------|
| **README.md** | Project overview & objectives | First introduction to project |
| **Why_Duality** | Philosophical motivation | Understanding the "why" behind the project |
| **DESIGN.md** | Technical architecture blueprint | Understanding the system design |
| **INSERTION_POINTS.md** | Concrete integration strategy | Implementing the integration |
| **BUILD_STEPS.md** | Step-by-step implementation | Following the build process |
| **AGENT_INSTRUCTIONS.md** | Condensed agent build guide | Quick reference for automation |
| **Glossary** | Key concepts & terminology | Looking up unfamiliar terms |
| **Diagrams** | Visual architecture representations | Understanding data flow & structure |
| **models/README.md** | External model references | Setting up GPT-NeoX or GPT-J |
| **CLAUDE.md** | This file — comprehensive guide | Onboarding or comprehensive reference |

### Diagram Reference

The `Diagrams` file contains 9 Mermaid diagrams (see Diagrams:1-124):

1. **High-Level Architecture** — Transformer + Resonance Cortex integration
2. **Internal Resonance Flow** — Q/K/V → Accumulator → Attractors → Synthetic K/V
3. **Attractor Formation Timeline** — Stabilization over time
4. **Static vs. Resonance Heads** — Side-by-side comparison
5. **Memory Flow** — How attractors modify downstream reasoning
6. **Insertion Points** — Hook locations in transformer pipeline
7. **Duality vs. RAG** — Comparison with retrieval-augmented systems
8. **Memory Tender ↔ Duality Bridge** — Future integration path
9. **Resonance Manifold Evolution** — Topography of attractor formation

To view diagrams, use a Mermaid-compatible viewer or paste into tools like:
- https://mermaid.live
- GitHub's built-in Mermaid rendering
- VS Code with Mermaid extension

---

## Conventions & Standards

### Code Style

**Python:**
- Follow PEP 8 style guidelines
- Use type hints for function signatures
- Document classes and methods with docstrings
- Keep line length ≤ 100 characters (transformer code convention)

**Naming Conventions:**
- Classes: `PascalCase` (e.g., `DraiResonanceLayer`)
- Functions/methods: `snake_case` (e.g., `apply_rotary_pos_emb`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_ATTRACTORS`)
- Private methods: `_leading_underscore`

### Documentation Standards

**Markdown Files:**
- Use clear hierarchical headings (H1 for title, H2 for sections)
- Include code blocks with language tags (```python, ```bash)
- Use tables for structured comparisons
- Keep lines wrapped at ~80-100 characters for readability
- Use em-dashes (–) instead of hyphens for ranges or breaks

**Code Comments:**
- Explain *why*, not *what* (code shows what)
- Document non-obvious design decisions
- Reference DESIGN.md or INSERTION_POINTS.md for architectural context
- Mark TODOs with `# TODO(username): description`

### Git Conventions

**Commit Messages:**
```
<type>: <subject>

<body (optional)>
```

**Types:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation only
- `refactor:` Code restructuring without behavior change
- `test:` Adding or updating tests
- `chore:` Maintenance tasks

**Examples:**
```
feat: Implement DRAI resonance layer with attractor formation
docs: Add comprehensive CLAUDE.md for AI assistants
refactor: Extract attractor decay logic into separate method
```

**Commit Practices:**
- Write clear, descriptive messages
- Keep commits atomic (one logical change per commit)
- Reference issues/PRs where applicable
- Ensure commits pass tests before pushing

### File Organization

**Import Order:**
1. Standard library imports
2. Third-party imports (PyTorch, NumPy, etc.)
3. Local application imports

**Directory Structure:**
- Keep related files together
- Separate source code (`src/`) from documentation (`docs/`)
- Use descriptive names (avoid abbreviations unless standard)

### Testing Standards

**Test Coverage:**
- Unit tests for all public methods
- Integration tests for attention mechanism modifications
- Shape tests for all tensor operations
- Gradient tests for backpropagation paths

**Test Naming:**
```python
def test_<functionality>_<condition>_<expected_result>():
    """Test that <functionality> <condition> results in <expected>."""
    pass
```

**Example:**
```python
def test_resonance_layer_forward_with_batch_returns_correct_shapes():
    """Test that resonance layer forward pass returns correct tensor shapes."""
    pass
```

---

## For AI Assistants

### Working on This Repository

**When starting a new task:**

1. **Read relevant documentation first:**
   - For architectural questions → Read DESIGN.md
   - For implementation questions → Read INSERTION_POINTS.md and BUILD_STEPS.md
   - For terminology → Read Glossary
   - For comprehensive overview → Read this file (CLAUDE.md)

2. **Understand the current phase:**
   - We are in **pre-implementation / design phase**
   - No source code exists yet in this repo
   - Implementation will happen in forked model repositories (gpt-neox, mesh-transformer-jax)

3. **Check git status:**
   ```bash
   git status
   git log --oneline -n 10
   ```

4. **Confirm the branch:**
   - Current: `claude/claude-md-mi4aogxbu135ukta-01RQUyFyqc1L225gtC4pE42v`
   - Ensure you're on the correct feature branch

### Common Tasks

#### Adding Documentation

**Before creating new docs:**
- Check if the information fits better in an existing file
- Maintain consistency with existing documentation style
- Update this CLAUDE.md if you add new files

**File naming:**
- Use UPPERCASE for primary documentation (DESIGN.md, BUILD_STEPS.md)
- Use descriptive names (INSERTION_POINTS.md, not INSERT.md)
- Avoid redundant "doc" suffix (README.md, not README_DOC.md)

#### Modifying Architecture

**If design changes are proposed:**
1. Update DESIGN.md first
2. Update INSERTION_POINTS.md if integration strategy changes
3. Update Diagrams if data flow changes
4. Update BUILD_STEPS.md if implementation steps change
5. Update Glossary if new concepts are introduced
6. Update this CLAUDE.md to reflect changes

**Always maintain consistency across all documentation.**

#### Answering Questions

**For questions about:**
- **"What is this project?"** → Reference README.md and Why_Duality
- **"How does it work?"** → Reference DESIGN.md and Diagrams
- **"Where do I integrate DRAI?"** → Reference INSERTION_POINTS.md
- **"How do I build it?"** → Reference BUILD_STEPS.md or AGENT_INSTRUCTIONS.md
- **"What does [term] mean?"** → Reference Glossary
- **"What's the overall picture?"** → Reference this CLAUDE.md

**Always cite file locations:** Use `file:line` format (e.g., DESIGN.md:24)

#### Implementation Guidance

**When asked to implement:**

1. **Clarify scope:**
   - Are we creating prototype code in this repo (`src/`)?
   - Or modifying external model repos (`models/gpt-neox/`)?

2. **Follow the roadmap:**
   - Phase 1: Create `drai_resonance_layer.py`
   - Phase 2: Modify `transformer.py` in target model
   - Phase 3: Write unit tests
   - Phase 4: Integration testing
   - Phase 5: Fine-tuning

3. **Reference specifications:**
   - Use INSERTION_POINTS.md for exact integration locations
   - Use DESIGN.md for architectural constraints
   - Use BUILD_STEPS.md for step-by-step process

4. **Maintain traceability:**
   - Comment code with references to design docs
   - Keep tensor shapes explicit
   - Document assumptions

### Key Considerations

**Architecture Constraints:**
- Resonance heads must output `[seq_len, batch, 1, head_dim]` tensors
- Concatenation happens **after** Q/K/V split, **before** attention
- Rotary embeddings must apply to resonance keys
- KV caching must include resonance heads
- Attention masks must not exclude resonance heads

**Performance Considerations:**
- Start with 1 resonance head (not multiple)
- Use GPT-J 6B for initial prototyping (faster than NeoX 20B)
- Test with small batch sizes first
- Monitor memory usage during attractor accumulation

**Common Pitfalls:**
- Forgetting to apply rotary embeddings to `K_DRAI`
- Incorrect tensor concatenation dimension (should be dim=2 for heads)
- Not updating attention masks for extra head
- Not handling KV cache shape changes
- Initializing attractors without decay rules

### Debugging Tips

**If model outputs are wrong:**
1. Test with zero-output resonance layer first (should match original)
2. Check tensor shapes at each step
3. Verify concatenation dimension
4. Ensure rotary embeddings applied correctly
5. Check attention mask doesn't exclude resonance head

**If training is unstable:**
1. Check attractor decay rates
2. Verify gradient flow through resonance layer
3. Monitor attractor count growth
4. Check for numerical issues (NaN, inf)
5. Reduce resonance head influence initially

**If memory usage is high:**
1. Limit maximum number of attractors
2. Implement aggressive decay for unused attractors
3. Use lower precision for attractor storage
4. Consider sparse attractor representations

### Code Review Checklist

When reviewing or writing code:

- [ ] Tensor shapes documented and correct
- [ ] Handles edge cases (empty sequences, single tokens)
- [ ] Rotary embeddings applied if needed
- [ ] KV caching updated appropriately
- [ ] Attention masks handled correctly
- [ ] Gradients can flow through all paths
- [ ] Follows PyTorch/NeoX conventions
- [ ] Includes docstrings and type hints
- [ ] References design docs in comments
- [ ] Unit tests written and passing
- [ ] No hardcoded magic numbers (use named constants)
- [ ] Efficient implementation (no unnecessary copies)

### Example Workflows

#### Workflow 1: Implementing the Resonance Layer

```bash
# 1. Navigate to target model repository
cd models/gpt-neox

# 2. Create feature branch
git checkout -b duality-resonance-layer

# 3. Create new file
touch megatron/model/drai_resonance_layer.py

# 4. Implement DraiResonanceLayer class
# (Reference DESIGN.md:14-21 and INSERTION_POINTS.md:26-27)

# 5. Write unit tests
touch tests/test_drai_resonance_layer.py

# 6. Run tests
pytest tests/test_drai_resonance_layer.py

# 7. Commit
git add megatron/model/drai_resonance_layer.py tests/test_drai_resonance_layer.py
git commit -m "feat: Implement DRAI resonance layer with attractor formation"

# 8. Push
git push origin duality-resonance-layer
```

#### Workflow 2: Updating Documentation

```bash
# 1. Ensure you're in Duality repo (not model repo)
cd /home/user/Duality

# 2. Edit relevant documentation
# (e.g., updating DESIGN.md with new architectural decision)

# 3. Update related files for consistency
# (INSERTION_POINTS.md, BUILD_STEPS.md, CLAUDE.md, etc.)

# 4. Stage changes
git add DESIGN.md INSERTION_POINTS.md CLAUDE.md

# 5. Commit with clear message
git commit -m "docs: Update architecture design with multi-head resonance support"

# 6. Push to current branch
git push -u origin claude/claude-md-mi4aogxbu135ukta-01RQUyFyqc1L225gtC4pE42v
```

#### Workflow 3: Adding a New Concept

```bash
# 1. Add definition to Glossary
# (Follow existing format and style)

# 2. Update DESIGN.md if it's an architectural concept

# 3. Add diagram to Diagrams if visual representation helps

# 4. Update CLAUDE.md to reference the new concept

# 5. Commit all changes together
git add Glossary DESIGN.md Diagrams CLAUDE.md
git commit -m "docs: Add concept of 'Resonance Decay Coefficient' to documentation"
```

### Best Practices for AI Assistants

1. **Always read before writing:**
   - Don't create redundant documentation
   - Check existing files for similar content
   - Maintain consistency with established patterns

2. **Be explicit about uncertainty:**
   - If design details are ambiguous, ask clarifying questions
   - Reference specific documentation sections when uncertain
   - Don't invent architectural details not specified in docs

3. **Maintain documentation coherence:**
   - When changing one file, check if others need updates
   - Keep the documentation map (this section) accurate
   - Update examples to match current state

4. **Respect the project phase:**
   - Don't rush into implementation without design clarity
   - Propose design improvements through documentation updates first
   - Follow the phased approach outlined in BUILD_STEPS.md

5. **Use precise language:**
   - "Attention head" not "head" (could mean attention or MLP)
   - "Resonance cortex" not just "cortex"
   - "Attractor" not "memory" (memory is broader)
   - "Synthetic K/V" not "fake K/V" or "generated K/V"

6. **Trace decisions to design docs:**
   - When implementing, cite design document justifications
   - When questioning a design, reference the original rationale
   - Maintain traceability from code to specification

### Getting Help

**If documentation is unclear:**
- Ask specific questions referencing file and line numbers
- Propose clarifying edits to documentation
- Check Glossary for terminology

**If architecture seems inconsistent:**
- Compare DESIGN.md with INSERTION_POINTS.md
- Check Diagrams for visual confirmation
- Note inconsistencies and propose resolutions

**If implementation path is ambiguous:**
- Reference BUILD_STEPS.md and AGENT_INSTRUCTIONS.md
- Check if multiple approaches are mentioned
- Ask for clarification on preferred approach

---

## Appendix

### Quick Command Reference

```bash
# Git operations
git status                              # Check current state
git log --oneline -n 10                # View recent commits
git checkout -b <branch-name>          # Create new branch
git push -u origin <branch-name>       # Push new branch

# Python environment
python3 -m venv .venv                  # Create virtual environment
source .venv/bin/activate              # Activate (Linux/Mac)
pip install -r requirements.txt        # Install dependencies

# Testing
pytest tests/                          # Run all tests
pytest tests/test_file.py              # Run specific test
pytest -v -s                           # Verbose output

# Model operations
git lfs install                        # Enable Git LFS
git lfs pull                          # Fetch LFS files
```

### Useful Links

**External Model Repositories:**
- GPT-NeoX: https://github.com/EleutherAI/gpt-neox
- GPT-J: https://github.com/kingoflolz/mesh-transformer-jax
- Model weights: https://huggingface.co/EleutherAI

**Tools:**
- Mermaid Live Editor: https://mermaid.live
- PyTorch Documentation: https://pytorch.org/docs
- Ollama: https://ollama.ai

**Project Resources:**
- License: Apache 2.0
- Repository: HalcyonAIR/Duality

### Version History

**v1.0 (2025-11-18):**
- Initial creation of CLAUDE.md
- Comprehensive documentation of design phase
- Complete guide for AI assistants
- Integration with all existing documentation

---

**End of CLAUDE.md**

*This document should be updated whenever significant changes are made to the project structure, architecture, or conventions. Always keep it synchronized with other documentation files.*
