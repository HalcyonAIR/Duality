#!/usr/bin/env python3
"""
DRAI V1 Accuracy Comparison Test

Compares baseline vs DRAI accuracy on simple QA tasks.
Uses pythia-70m for fast iteration.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.drai import apply_drai_v1, get_v1_conservative_config, get_drai_v1_stats


# Simple QA dataset - test pattern recognition / memory
TEST_CASES = [
    # (prompt, expected_contains)
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Italy is", "Rome"),
    ("Water freezes at", "32"),
    ("The sun rises in the", "east"),
    ("2 + 2 =", "4"),
    ("3 * 3 =", "9"),
    ("The color of grass is", "green"),
    ("The opposite of hot is", "cold"),
    ("Dogs say", "bark"),
    # Story comprehension (pattern)
    ("John has a red ball. Mary has a blue ball. John's ball is", "red"),
    ("Alice went to school. Bob went to work. Alice went to", "school"),
    ("The cat sat on the mat. The dog sat on the rug. The cat sat on the", "mat"),
    # Sequence completion
    ("1, 2, 3,", "4"),
    ("A, B, C,", "D"),
    ("Monday, Tuesday,", "Wednesday"),
]


def test_accuracy(model, tokenizer, test_cases, label=""):
    """Test model accuracy on QA cases."""
    correct = 0
    total = len(test_cases)

    for prompt, expected in test_cases:
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        continuation = generated[len(prompt):].strip().lower()

        # Check if expected answer is in the continuation
        is_correct = expected.lower() in continuation
        correct += int(is_correct)

        status = "✓" if is_correct else "✗"
        print(f"  {status} '{prompt}' → '{continuation[:20]}...' (expect: {expected})")

    accuracy = correct / total * 100
    return accuracy, correct, total


def main():
    print("\n" + "="*70)
    print("DRAI V1 - Accuracy Comparison Test")
    print("="*70)

    model_name = "EleutherAI/pythia-70m"

    print(f"\nModel: {model_name}")
    print(f"Test cases: {len(TEST_CASES)}")
    print("\n" + "-"*70)

    # Load model and tokenizer
    print("\n[1/4] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )

    # Baseline test
    print("\n[2/4] Testing BASELINE accuracy...")
    baseline_acc, baseline_correct, total = test_accuracy(
        model, tokenizer, TEST_CASES, "Baseline"
    )
    print(f"\nBaseline: {baseline_correct}/{total} = {baseline_acc:.1f}%")

    # Apply DRAI
    print("\n[3/4] Applying DRAI V1...")
    config = get_v1_conservative_config()
    model = apply_drai_v1(model, config=config)

    # Run some warm-up passes to let attractors form
    print("\n[4/4] Testing DRAI accuracy...")

    # First pass - attractors forming
    print("\nPass 1 (burn-in):")
    drai_acc1, drai_correct1, _ = test_accuracy(
        model, tokenizer, TEST_CASES, "DRAI Pass 1"
    )

    # Second pass - attractors should be active
    print("\nPass 2 (with attractors):")
    drai_acc2, drai_correct2, _ = test_accuracy(
        model, tokenizer, TEST_CASES, "DRAI Pass 2"
    )

    # Get stats
    stats = get_drai_v1_stats(model)

    # Results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)

    print(f"\nBaseline accuracy:      {baseline_acc:.1f}% ({baseline_correct}/{total})")
    print(f"DRAI Pass 1 accuracy:   {drai_acc1:.1f}% ({drai_correct1}/{total})")
    print(f"DRAI Pass 2 accuracy:   {drai_acc2:.1f}% ({drai_correct2}/{total})")

    improvement = drai_acc2 - baseline_acc
    print(f"\nImprovement (Pass 2):   {improvement:+.1f}%")

    print(f"\nDRAI Statistics:")
    print(f"  - Layers: {stats['num_drai_layers']}")
    print(f"  - Active attractors: {stats['total_active']}")
    print(f"  - Total strength: {stats['total_strength']:.2f}")

    if stats['layers']:
        layer_stats = stats['layers'][0]
        print(f"  - Burn-in progress: {layer_stats.get('burn_in_progress', 0):.1f}%")

    print("\n" + "="*70)

    if improvement > 0:
        print(f"✅ DRAI shows +{improvement:.1f}% improvement")
    elif improvement == 0:
        print(f"➖ DRAI shows no change (neutral)")
    else:
        print(f"⚠️  DRAI shows {improvement:.1f}% degradation")

    print("="*70 + "\n")

    return improvement >= 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
