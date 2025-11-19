# Lessons Learned

This document captures practical insights, debugging stories, and validation results from implementing and testing the Duality DRAI architecture.

---

## Implementation Gotchas

### Injection Toggle Must Be Enabled

**Date**: November 2025
**Issue**: During initial testing, DRAI heads and normal attention heads showed identical behavior (0% difference in metrics).

**Root Cause**: The synthetic K/V injection mechanism was accidentally disabled during development.

**Discovery**: The issue was only caught when comparing head-level metrics. With injection disabled, DRAI heads behaved identically to standard attention heads, masking whether the resonance mechanism was functioning at all.

**Resolution**: Verified that the injection toggle was properly enabled in the attention modification code.

**Validation**: With injection properly enabled, DRAI heads now show a **~3% increase** compared to normal attention heads, confirming the resonance mechanism is actively influencing the attention computation.

**Lesson**: Always verify injection is active when testing. A simple sanity check is to compare DRAI head behavior to standard heads - you should see measurable differences (~3% in our tests) if the resonance cortex is properly grafted in.

**Recommended Verification Steps**:
1. Run inference with both DRAI and standard heads instrumented for metrics
2. Compare attention scores/activations between head types
3. Expect ~3% divergence if injection is working
4. If heads show identical behavior, check injection toggle immediately

---

## Experimental Results

### DRAI Head Performance Delta

**Metric**: Attention activation magnitude (or similar - update with specific metric)
**Observation**: DRAI heads show ~3% increase compared to standard attention heads when injection is enabled
**Interpretation**: This delta indicates the resonance mechanism is successfully influencing the attention computation with synthetic K/V pairs
**Next Steps**: Characterize whether this increase correlates with pattern reinforcement and attractor stabilization over longer contexts

---

## Future Sections

As we continue development, add findings under these categories:

- **Memory Formation**: Observations about attractor stabilization over time
- **Performance Impact**: Computational overhead and inference speed
- **Hyperparameter Tuning**: Resonance accumulator thresholds, attractor decay rates, etc.
- **Edge Cases**: Unexpected behaviors or failure modes
- **Integration Challenges**: Platform-specific issues (JAX vs PyTorch, Ollama conversion, etc.)

---

*This document is a living record. Update it as new insights emerge.*
