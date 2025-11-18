# Source Code

This directory contains the core implementation of the Dynamic Resonance AI (DRAI) architecture for Project Duality.

## Structure

- **drai/** - Core DRAI resonance layer implementation
  - `resonance_layer.py` - Main DraiResonanceLayer class
  - `attractor.py` - Attractor accumulation and pattern detection
  - `utils.py` - Helper functions and utilities

## Overview

The DRAI module implements a resonance-based memory system that can be grafted onto transformer attention heads. It maintains a set of stable attractors in latent space and generates synthetic K/V pairs to inject into the attention mechanism.

### Key Components

**DraiResonanceLayer**: The main module that orchestrates resonance head behavior
- Receives query vectors from the transformer
- Routes them through the attractor accumulation system
- Returns synthetic key/value pairs for attention mixing

**Attractor System**: Pattern detection and memory formation
- Detects recurring latent patterns
- Forms stable attractors with strength values
- Decays unused attractors over time
- Maintains mutual exclusivity between match and novel detection

See `DESIGN.md` and `INSERTION_POINTS.md` in the root directory for architectural details.
