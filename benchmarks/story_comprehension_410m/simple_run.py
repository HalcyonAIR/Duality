#!/usr/bin/env python3
"""
Simple DRAI V1 Benchmark for pythia-410m

Uses trivial stories with one-word answers that a 410M model can handle.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.drai import apply_drai_v1, get_v1_conservative_config, get_drai_v1_stats


# Simple stories with one-word answers
SIMPLE_STORIES = [
    {
        "story": "The wagon was red.",
        "question": "What color was the wagon?",
        "answer": "red"
    },
    {
        "story": "Mary had a cat named Whiskers.",
        "question": "What was the cat's name?",
        "answer": "whiskers"
    },
    {
        "story": "John lived in Paris.",
        "question": "Where did John live?",
        "answer": "paris"
    },
    {
        "story": "The key was hidden under the mat.",
        "question": "Where was the key hidden?",
        "answer": "mat"
    },
    {
        "story": "Sarah worked as a doctor.",
        "question": "What was Sarah's job?",
        "answer": "doctor"
    },
    {
        "story": "The meeting was on Tuesday.",
        "question": "What day was the meeting?",
        "answer": "tuesday"
    },
    {
        "story": "Tom bought a blue car.",
        "question": "What color was the car?",
        "answer": "blue"
    },
    {
        "story": "The password was 7842.",
        "question": "What was the password?",
        "answer": "7842"
    },
    {
        "story": "Emma's favorite fruit was apple.",
        "question": "What was Emma's favorite fruit?",
        "answer": "apple"
    },
    {
        "story": "The book had 200 pages.",
        "question": "How many pages did the book have?",
        "answer": "200"
    },
    {
        "story": "The dog was named Max.",
        "question": "What was the dog's name?",
        "answer": "max"
    },
    {
        "story": "Lisa went to London.",
        "question": "Where did Lisa go?",
        "answer": "london"
    },
    {
        "story": "The house was yellow.",
        "question": "What color was the house?",
        "answer": "yellow"
    },
    {
        "story": "Bob is a teacher.",
        "question": "What is Bob's profession?",
        "answer": "teacher"
    },
    {
        "story": "The code was 1234.",
        "question": "What was the code?",
        "answer": "1234"
    },
    {
        "story": "The ball was green.",
        "question": "What color was the ball?",
        "answer": "green"
    },
    {
        "story": "Anna has a rabbit.",
        "question": "What pet does Anna have?",
        "answer": "rabbit"
    },
    {
        "story": "The train left at noon.",
        "question": "When did the train leave?",
        "answer": "noon"
    },
    {
        "story": "Mike lives in Tokyo.",
        "question": "Where does Mike live?",
        "answer": "tokyo"
    },
    {
        "story": "The flower was pink.",
        "question": "What color was the flower?",
        "answer": "pink"
    },
]


def evaluate_model(model, tokenizer, stories, model_name="Model"):
    """Evaluate model on simple stories."""
    print(f"\n{'='*50}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*50}")

    results = []

    for i, item in enumerate(stories, 1):
        prompt = f"{item['story']}\n\nQuestion: {item['question']}\nAnswer:"

        inputs = tokenizer(prompt, return_tensors="pt")

        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=10,
            do_sample=False,  # Greedy for consistency
            pad_token_id=tokenizer.pad_token_id,
        )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip().lower()

        expected = item["answer"].lower()

        # Check if answer appears in response
        clean_gen = re.sub(r"[^a-z0-9 ]+", "", generated)
        correct = expected in clean_gen

        results.append(correct)
        print("✓" if correct else "✗", end="", flush=True)

    correct_count = sum(results)
    accuracy = correct_count / len(stories) * 100

    print(f"\n\nAccuracy: {correct_count}/{len(stories)} ({accuracy:.1f}%)")
    return accuracy


def main():
    print("="*50)
    print("SIMPLE DRAI V1 BENCHMARK")
    print("="*50)
    print(f"\nTest cases: {len(SIMPLE_STORIES)}")

    # Load model
    model_name = "EleutherAI/pythia-410m"
    print(f"\nLoading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_baseline = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )
    model_baseline.eval()

    # Baseline
    print("\n[1/2] Testing BASELINE...")
    baseline_acc = evaluate_model(
        model_baseline, tokenizer, SIMPLE_STORIES,
        "Baseline (no DRAI)"
    )

    # DRAI
    print("\n[2/2] Testing DRAI V1...")
    model_drai = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )
    model_drai.eval()

    config = get_v1_conservative_config()
    config.burn_in_threshold = 10.0  # Lower for short stories
    apply_drai_v1(model_drai, config)

    drai_acc = evaluate_model(
        model_drai, tokenizer, SIMPLE_STORIES,
        "V1 DRAI"
    )

    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Baseline: {baseline_acc:.1f}%")
    print(f"DRAI V1:  {drai_acc:.1f}%")
    print(f"Delta:    {drai_acc - baseline_acc:+.1f}%")
    print("="*50)


if __name__ == "__main__":
    main()
