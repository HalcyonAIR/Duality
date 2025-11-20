#!/usr/bin/env python3
"""
Pure Python DRAI V1 Algorithm Test
===================================

Tests the core attractor algorithm without PyTorch/NumPy.
Uses only Python stdlib (math, random).

This validates that the algorithm logic is correct.
"""

import math
import random
from typing import List, Tuple

# =============================================================================
# Vector operations (pure Python)
# =============================================================================

def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))

def normalize(v: List[float], eps: float = 1e-8) -> List[float]:
    n = norm(v) + eps
    return [x / n for x in v]

def scale(v: List[float], s: float) -> List[float]:
    return [x * s for x in v]

def add(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]

def sub(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]

def zeros(d: int) -> List[float]:
    return [0.0] * d

def randn(d: int, scale: float = 1e-3) -> List[float]:
    return [random.gauss(0, scale) for _ in range(d)]

# =============================================================================
# DRAI V1 Algorithm (Pure Python)
# =============================================================================

class PurePythonDRAIV1:
    """
    Pure Python implementation of DRAI V1 for testing.
    """

    def __init__(
        self,
        d: int = 64,
        max_attractors: int = 16,
        theta_match: float = 0.8,
        alpha_update: float = 0.05,
        lambda_decay: float = 0.995,
        strength_init: float = 0.5,
        strength_min: float = 1e-3,
        max_influence_scale: float = 0.15,
        burn_in_threshold: float = 50.0,
    ):
        self.d = d
        self.M = max_attractors
        self.theta_match = theta_match
        self.alpha_update = alpha_update
        self.lambda_decay = lambda_decay
        self.strength_init = strength_init
        self.strength_min = strength_min
        self.max_influence_scale = max_influence_scale
        self.burn_in_threshold = burn_in_threshold

        # State
        self.A = [randn(d) for _ in range(max_attractors)]  # Attractor vectors
        self.S = [0.0] * max_attractors  # Strengths
        self.timestep = 0

    def process(self, queries: List[List[float]]) -> List[float]:
        """
        Process a batch of query vectors.

        Args:
            queries: List of query vectors, each of dimension d

        Returns:
            field_vector: The resonance field (or zeros if burn-in active)
        """
        # (1) Detect matches
        matches = []  # (query_idx, attractor_idx, score)
        novels = []   # query indices that don't match

        for qi, q in enumerate(queries):
            q_norm = normalize(q)

            best_idx = -1
            best_score = -1.0

            for ai in range(self.M):
                if self.S[ai] > self.strength_min:
                    a_norm = normalize(self.A[ai])
                    score = dot(q_norm, a_norm)
                    if score > best_score:
                        best_score = score
                        best_idx = ai

            if best_idx >= 0 and best_score > self.theta_match:
                matches.append((qi, best_idx, best_score))
            else:
                novels.append(qi)

        # (2) Accumulate: Update matched attractors
        counts = [0] * self.M
        delta_sums = [zeros(self.d) for _ in range(self.M)]

        for qi, ai, _ in matches:
            counts[ai] += 1
            delta = sub(queries[qi], self.A[ai])
            delta_sums[ai] = add(delta_sums[ai], delta)

        for ai in range(self.M):
            if counts[ai] > 0:
                # Centroid update
                mean_delta = scale(delta_sums[ai], 1.0 / counts[ai])
                update = scale(mean_delta, self.alpha_update)
                self.A[ai] = add(self.A[ai], update)

                # Strength update
                gamma = 0.01
                self.S[ai] = (1 - gamma) * self.S[ai] + counts[ai]

        # (3) Assign novel patterns to free slots
        free_slots = [i for i in range(self.M) if self.S[i] < self.strength_min]

        for i, qi in enumerate(novels):
            if i >= len(free_slots):
                break
            slot = free_slots[i]
            self.A[slot] = queries[qi].copy()
            self.S[slot] = self.strength_init

        # (4) Decay
        for i in range(self.M):
            self.S[i] *= self.lambda_decay

        # (5) Evict weak attractors
        for i in range(self.M):
            if self.S[i] < self.strength_min:
                self.A[i] = randn(self.d)
                self.S[i] = 0.0

        self.timestep += 1

        # (6) Generate field vector
        total_strength = sum(self.S) + 1e-8

        # Burn-in check
        if total_strength < self.burn_in_threshold:
            return zeros(self.d)

        # Weighted mean
        field = zeros(self.d)
        for i in range(self.M):
            if self.S[i] > self.strength_min:
                weighted = scale(self.A[i], self.S[i])
                field = add(field, weighted)

        field = scale(field, 1.0 / total_strength)

        # Normalize and scale
        field_unit = normalize(field)
        influence = math.tanh(total_strength) * self.max_influence_scale

        return scale(field_unit, influence)

    def get_stats(self):
        alive = sum(1 for s in self.S if s > self.strength_min)
        total = sum(self.S)
        return {
            "num_alive": alive,
            "total_strength": total,
            "timestep": self.timestep,
            "burn_in_complete": total >= self.burn_in_threshold,
        }


# =============================================================================
# Tests
# =============================================================================

def test_basic_algorithm():
    """Test that the algorithm runs and produces expected behavior."""
    print("=" * 60)
    print("DRAI V1 Pure Python Test")
    print("=" * 60)

    random.seed(42)

    drai = PurePythonDRAIV1(
        d=64,
        max_attractors=16,
        theta_match=0.8,
        burn_in_threshold=10.0,  # Lower for faster testing
    )

    print("\n[1] Initial state:")
    stats = drai.get_stats()
    print(f"    Alive attractors: {stats['num_alive']}")
    print(f"    Total strength: {stats['total_strength']:.2f}")
    print(f"    Burn-in complete: {stats['burn_in_complete']}")

    # Generate some test queries
    print("\n[2] Processing queries...")

    # Create a recurring pattern (should form an attractor)
    pattern_a = [random.gauss(0, 1) for _ in range(64)]
    pattern_b = [random.gauss(0, 1) for _ in range(64)]

    # Process multiple batches
    for batch in range(20):
        # Mix of pattern_a, pattern_b, and noise
        queries = []

        # Add pattern_a with slight noise
        for _ in range(3):
            noisy = [x + random.gauss(0, 0.1) for x in pattern_a]
            queries.append(noisy)

        # Add pattern_b with slight noise
        for _ in range(2):
            noisy = [x + random.gauss(0, 0.1) for x in pattern_b]
            queries.append(noisy)

        # Add random noise
        queries.append([random.gauss(0, 1) for _ in range(64)])

        field = drai.process(queries)

        if batch % 5 == 0:
            stats = drai.get_stats()
            field_norm = norm(field)
            print(f"    Batch {batch:2d}: alive={stats['num_alive']:2d}, "
                  f"strength={stats['total_strength']:6.2f}, "
                  f"field_norm={field_norm:.4f}")

    print("\n[3] Final state:")
    stats = drai.get_stats()
    print(f"    Alive attractors: {stats['num_alive']}")
    print(f"    Total strength: {stats['total_strength']:.2f}")
    print(f"    Timestep: {stats['timestep']}")
    print(f"    Burn-in complete: {stats['burn_in_complete']}")

    # Verify expected behavior
    print("\n[4] Verification:")

    passed = True

    # Should have formed attractors
    if stats['num_alive'] < 2:
        print("    ✗ FAIL: Should have at least 2 attractors (for patterns A and B)")
        passed = False
    else:
        print(f"    ✓ PASS: Formed {stats['num_alive']} attractors")

    # Burn-in should be complete
    if not stats['burn_in_complete']:
        print("    ✗ FAIL: Burn-in should be complete after 20 batches")
        passed = False
    else:
        print("    ✓ PASS: Burn-in completed")

    # Field should be non-zero after burn-in
    field = drai.process([[random.gauss(0, 1) for _ in range(64)]])
    if norm(field) < 1e-6:
        print("    ✗ FAIL: Field should be non-zero after burn-in")
        passed = False
    else:
        print(f"    ✓ PASS: Field norm = {norm(field):.4f}")

    # Pattern matching test
    print("\n[5] Pattern matching test:")

    # Process pattern_a and check it matches existing attractor
    initial_strength = sum(drai.S)
    for _ in range(5):
        noisy_a = [x + random.gauss(0, 0.05) for x in pattern_a]
        drai.process([noisy_a])

    final_strength = sum(drai.S)
    strength_gained = final_strength - initial_strength * (drai.lambda_decay ** 5)

    if strength_gained > 0:
        print(f"    ✓ PASS: Pattern reinforced attractor (Δ strength ≈ {strength_gained:.2f})")
    else:
        print("    ✗ FAIL: Pattern should reinforce existing attractor")
        passed = False

    print("\n" + "=" * 60)
    if passed:
        print("✅ ALL TESTS PASSED - Algorithm logic is correct!")
    else:
        print("❌ SOME TESTS FAILED - Check algorithm implementation")
    print("=" * 60)

    return passed


def test_burn_in():
    """Test that burn-in gating works correctly."""
    print("\n" + "=" * 60)
    print("Burn-in Gating Test")
    print("=" * 60)

    random.seed(123)

    drai = PurePythonDRAIV1(
        d=32,
        max_attractors=8,
        burn_in_threshold=20.0,  # Need 20 total strength
    )

    # Process just one query - should still be in burn-in
    field = drai.process([[random.gauss(0, 1) for _ in range(32)]])

    if norm(field) < 1e-8:
        print("✓ PASS: Field is zero during burn-in")
    else:
        print("✗ FAIL: Field should be zero during burn-in")
        return False

    # Process enough to exit burn-in
    for _ in range(50):
        queries = [[random.gauss(0, 1) for _ in range(32)] for _ in range(5)]
        field = drai.process(queries)

    if norm(field) > 1e-6:
        print(f"✓ PASS: Field is non-zero after burn-in (norm={norm(field):.4f})")
    else:
        print("✗ FAIL: Field should be non-zero after burn-in")
        return False

    return True


if __name__ == "__main__":
    test1 = test_basic_algorithm()
    test2 = test_burn_in()

    print("\n" + "=" * 60)
    if test1 and test2:
        print("🎯 ALL ALGORITHM TESTS PASSED")
    else:
        print("⚠️  SOME TESTS FAILED")
    print("=" * 60)
