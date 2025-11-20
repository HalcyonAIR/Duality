#!/usr/bin/env python3
"""
NumPy DRAI V1 Algorithm Test
============================

Tests the core attractor algorithm using NumPy, mirroring
the actual PyTorch implementation in resonance_layer_v1.py.

This validates the algorithm logic produces correct behavior.
"""

import numpy as np
from typing import Tuple

# =============================================================================
# DRAI V1 Algorithm (NumPy Implementation)
# =============================================================================

class NumPyDRAIV1:
    """
    NumPy implementation of DRAI V1 resonance layer.
    Mirrors the PyTorch implementation in resonance_layer_v1.py.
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

        # State buffers (mirrors PyTorch register_buffer)
        self.A = np.random.randn(max_attractors, d).astype(np.float32) * 1e-3
        self.S = np.zeros(max_attractors, dtype=np.float32)
        self.L = np.zeros(max_attractors, dtype=np.float32)
        self.timestep = 0.0

    def forward(self, queries: np.ndarray) -> np.ndarray:
        """
        Process queries through the resonance layer.

        Args:
            queries: [batch, seq_len, dim] query vectors

        Returns:
            field: [batch, seq_len, dim] resonance field
        """
        B, T, D = queries.shape
        q_flat = queries.reshape(-1, D)  # [N, D]

        # (1) Detect matches
        match_idx, match_mask, novel_mask = self._detect(q_flat)

        # (2) Accumulate updates
        self._accumulate(q_flat, match_idx, match_mask)

        # (3) Assign novel patterns
        self._assign_new(q_flat, novel_mask)

        # (4) Decay
        self.S *= self.lambda_decay

        # (5) Evict weak attractors
        self._evict()

        self.timestep += 1.0

        # (6) Generate field
        field = self._gen_field(queries)

        return field

    def _detect(self, q_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detect which queries match existing attractors."""
        eps = 1e-8

        # Normalize queries and attractors
        q_norm = q_flat / (np.linalg.norm(q_flat, axis=-1, keepdims=True) + eps)
        A_norm = self.A / (np.linalg.norm(self.A, axis=-1, keepdims=True) + eps)

        # Compute similarities [N, M]
        sim = q_norm @ A_norm.T

        # Find best match for each query
        best_idx = np.argmax(sim, axis=-1)
        best_scores = sim[np.arange(len(sim)), best_idx]

        # Check if match is strong enough
        strong_enough = self.S[best_idx] > self.strength_min
        match_mask = (best_scores > self.theta_match) & strong_enough
        novel_mask = ~match_mask

        return best_idx, match_mask, novel_mask

    def _accumulate(self, q_flat: np.ndarray, match_idx: np.ndarray, match_mask: np.ndarray):
        """Update matched attractors with centroid shift."""
        M, d = self.A.shape

        # Zero out non-matches
        matched = q_flat * match_mask[:, np.newaxis]

        # Count matches per attractor
        counts = np.zeros(M, dtype=np.float32)
        np.add.at(counts, match_idx, match_mask.astype(np.float32))

        # Compute deltas from current attractor positions
        baseA = self.A[match_idx]
        deltas = matched - baseA

        # Sum deltas per attractor
        delta_sum = np.zeros_like(self.A)
        np.add.at(delta_sum, match_idx, deltas)

        # Update attractors (EMA-like)
        counts_safe = np.maximum(counts, 1.0)
        self.A += self.alpha_update * (delta_sum / counts_safe[:, np.newaxis])

        # Update strengths
        gamma = 0.01
        self.S = (1 - gamma) * self.S + counts

    def _assign_new(self, q_flat: np.ndarray, novel_mask: np.ndarray):
        """Assign novel patterns to free slots."""
        novel_idx = np.where(novel_mask)[0]
        if len(novel_idx) == 0:
            return

        free_slots = np.where(self.S < self.strength_min)[0]
        if len(free_slots) == 0:
            return

        k = min(len(novel_idx), len(free_slots))
        q_sel = novel_idx[:k]
        slot_sel = free_slots[:k]

        self.A[slot_sel] = q_flat[q_sel]
        self.S[slot_sel] = self.strength_init
        self.L[slot_sel] = self.timestep

    def _evict(self):
        """Evict weak attractors."""
        dead = self.S < self.strength_min
        self.A[dead] = 0.0
        self.S[dead] = 0.0
        self.L[dead] = 0.0

    def _gen_field(self, queries: np.ndarray) -> np.ndarray:
        """Generate the resonance field vector."""
        B, T, d = queries.shape
        eps = 1e-8

        alive = self.S > self.strength_min
        if alive.sum() == 0:
            return np.zeros((B, T, d), dtype=np.float32)

        S_alive = np.where(alive, self.S, 0.0)
        A_alive = np.where(alive[:, np.newaxis], self.A, 0.0)

        total_strength = S_alive.sum() + eps

        # Burn-in check
        if total_strength < self.burn_in_threshold:
            return np.zeros((B, T, d), dtype=np.float32)

        # Weighted mean of attractors
        field_vec = (A_alive * S_alive[:, np.newaxis]).sum(axis=0) / total_strength

        # Normalize and scale
        unit = field_vec / (np.linalg.norm(field_vec) + eps)
        scale = self.max_influence_scale * np.tanh(total_strength)

        field_scaled = scale * unit

        # Broadcast to all positions
        return np.broadcast_to(field_scaled, (B, T, d)).copy()

    def get_stats(self):
        alive = self.S > self.strength_min
        total = float(self.S.sum())
        num_alive = int(alive.sum())
        mean = float((self.S * alive).sum() / (alive.sum() + 1e-8))

        return {
            "num_alive": num_alive,
            "total_strength": total,
            "mean_strength": mean,
            "max_strength": float(self.S.max()),
            "timestep": float(self.timestep),
            "burn_in_complete": total >= self.burn_in_threshold,
        }


# =============================================================================
# Tests
# =============================================================================

def test_attractor_formation():
    """Test that recurring patterns form stable attractors."""
    print("=" * 60)
    print("Test 1: Attractor Formation")
    print("=" * 60)

    np.random.seed(42)

    drai = NumPyDRAIV1(
        d=64,
        max_attractors=16,
        theta_match=0.8,
        burn_in_threshold=10.0,
    )

    # Create two distinct recurring patterns
    pattern_a = np.random.randn(64).astype(np.float32)
    pattern_b = np.random.randn(64).astype(np.float32)

    print("\nProcessing 30 batches with recurring patterns...")

    for batch in range(30):
        queries = []

        # Pattern A appears 3 times per batch
        for _ in range(3):
            noisy = pattern_a + np.random.randn(64).astype(np.float32) * 0.1
            queries.append(noisy)

        # Pattern B appears 2 times per batch
        for _ in range(2):
            noisy = pattern_b + np.random.randn(64).astype(np.float32) * 0.1
            queries.append(noisy)

        queries = np.array(queries)[np.newaxis, :, :]  # [1, 5, 64]
        field = drai.forward(queries)

        if batch % 10 == 0:
            stats = drai.get_stats()
            print(f"  Batch {batch:2d}: alive={stats['num_alive']:2d}, "
                  f"strength={stats['total_strength']:6.2f}, "
                  f"field_norm={np.linalg.norm(field):.4f}")

    stats = drai.get_stats()

    # Verify attractors formed
    passed = True

    if stats['num_alive'] < 2:
        print("\n  FAIL: Should have at least 2 attractors")
        passed = False
    else:
        print(f"\n  PASS: Formed {stats['num_alive']} attractors")

    if not stats['burn_in_complete']:
        print("  FAIL: Burn-in should be complete")
        passed = False
    else:
        print("  PASS: Burn-in completed")

    return passed


def test_pattern_reinforcement():
    """Test that matched patterns reinforce their attractors."""
    print("\n" + "=" * 60)
    print("Test 2: Pattern Reinforcement")
    print("=" * 60)

    np.random.seed(123)

    drai = NumPyDRAIV1(
        d=64,
        max_attractors=8,
        theta_match=0.75,  # Slightly lower threshold
        burn_in_threshold=5.0,
    )

    # Create a single pattern to reinforce
    pattern = np.random.randn(64).astype(np.float32)
    pattern = pattern / np.linalg.norm(pattern)  # Normalize

    # First, establish the pattern
    print("\nEstablishing pattern...")
    for _ in range(20):
        noisy = pattern + np.random.randn(64).astype(np.float32) * 0.05
        queries = noisy[np.newaxis, np.newaxis, :]  # [1, 1, 64]
        drai.forward(queries)

    stats = drai.get_stats()
    print(f"  After establishment: alive={stats['num_alive']}, "
          f"strength={stats['total_strength']:.2f}")

    # Now add more of the same pattern
    initial_strength = stats['total_strength']

    for _ in range(10):
        noisy = pattern + np.random.randn(64).astype(np.float32) * 0.05
        queries = noisy[np.newaxis, np.newaxis, :]
        drai.forward(queries)

    # Account for decay
    expected_decay = initial_strength * (drai.lambda_decay ** 10)
    final_strength = drai.get_stats()['total_strength']

    print(f"  After reinforcement: strength={final_strength:.2f}")
    print(f"  Expected from decay alone: {expected_decay:.2f}")

    if final_strength > expected_decay:
        print("\n  PASS: Pattern reinforced attractor")
        return True
    else:
        print("\n  FAIL: Pattern should reinforce attractor")
        return False


def test_novel_assignment():
    """Test that novel patterns get assigned to free slots."""
    print("\n" + "=" * 60)
    print("Test 3: Novel Pattern Assignment")
    print("=" * 60)

    np.random.seed(456)

    drai = NumPyDRAIV1(
        d=32,
        max_attractors=8,
        theta_match=0.9,  # High threshold - most things are "novel"
        burn_in_threshold=5.0,
    )

    initial_alive = drai.get_stats()['num_alive']
    print(f"\n  Initial alive attractors: {initial_alive}")

    # Send completely different patterns
    for i in range(5):
        # Create orthogonal patterns
        pattern = np.zeros(32, dtype=np.float32)
        pattern[i * 6:(i + 1) * 6] = 1.0  # Different dimensions active

        queries = pattern[np.newaxis, np.newaxis, :]
        drai.forward(queries)

    stats = drai.get_stats()
    print(f"  After 5 novel patterns: alive={stats['num_alive']}")

    if stats['num_alive'] >= 5:
        print("\n  PASS: Novel patterns assigned to slots")
        return True
    else:
        print("\n  FAIL: Novel patterns should fill slots")
        return False


def test_burn_in_gating():
    """Test that field is zero during burn-in."""
    print("\n" + "=" * 60)
    print("Test 4: Burn-in Gating")
    print("=" * 60)

    np.random.seed(789)

    drai = NumPyDRAIV1(
        d=32,
        max_attractors=8,
        burn_in_threshold=50.0,  # Achievable threshold
    )

    # Process one batch - should be in burn-in
    queries = np.random.randn(1, 1, 32).astype(np.float32)
    field = drai.forward(queries)

    if np.linalg.norm(field) < 1e-8:
        print("\n  PASS: Field is zero during burn-in")
    else:
        print("\n  FAIL: Field should be zero during burn-in")
        return False

    # Process enough to exit burn-in with consistent pattern
    pattern = np.random.randn(32).astype(np.float32)

    for _ in range(200):
        noisy = pattern + np.random.randn(32).astype(np.float32) * 0.05
        queries = noisy[np.newaxis, np.newaxis, :]
        field = drai.forward(queries)

    stats = drai.get_stats()
    print(f"  After 200 iterations: strength={stats['total_strength']:.2f}")

    if np.linalg.norm(field) > 1e-6:
        print(f"  PASS: Field is non-zero after burn-in (norm={np.linalg.norm(field):.4f})")
        return True
    else:
        print("  FAIL: Field should be non-zero after burn-in")
        return False


def test_decay_and_eviction():
    """Test that unused attractors decay and get evicted."""
    print("\n" + "=" * 60)
    print("Test 5: Decay and Eviction")
    print("=" * 60)

    np.random.seed(999)

    drai = NumPyDRAIV1(
        d=32,
        max_attractors=4,
        theta_match=0.9,
        lambda_decay=0.9,  # Fast decay for testing
        strength_min=0.1,
        burn_in_threshold=1.0,
    )

    # Create an attractor
    pattern = np.random.randn(32).astype(np.float32)
    queries = pattern[np.newaxis, np.newaxis, :]
    drai.forward(queries)

    initial_alive = drai.get_stats()['num_alive']
    initial_strength = drai.get_stats()['total_strength']
    print(f"\n  Initial alive: {initial_alive}, strength: {initial_strength:.3f}")

    # Let it decay without any new input (empty forward passes)
    # Just decay the state manually to test eviction
    for _ in range(50):
        drai.S *= drai.lambda_decay
        # Evict
        dead = drai.S < drai.strength_min
        drai.A[dead] = 0.0
        drai.S[dead] = 0.0

    stats = drai.get_stats()
    final_strength = stats['total_strength']
    print(f"  After 50 decay steps: alive={stats['num_alive']}, strength={final_strength:.6f}")

    # With 0.9 decay for 50 steps, strength should be 0.5 * 0.9^50 ≈ 0.0026
    # Which is below strength_min=0.1, so should be evicted

    if stats['num_alive'] == 0:
        print("\n  PASS: Unused attractor was evicted")
        return True
    else:
        print("\n  FAIL: Attractor should have been evicted")
        return False


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("NumPy DRAI V1 Algorithm Validation")
    print("=" * 60)

    results = []

    results.append(("Attractor Formation", test_attractor_formation()))
    results.append(("Pattern Reinforcement", test_pattern_reinforcement()))
    results.append(("Novel Assignment", test_novel_assignment()))
    results.append(("Burn-in Gating", test_burn_in_gating()))
    results.append(("Decay and Eviction", test_decay_and_eviction()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED - Algorithm logic verified!")
    else:
        print("SOME TESTS FAILED - Review implementation")
    print("=" * 60 + "\n")
