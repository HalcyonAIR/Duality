#!/usr/bin/env python3
"""
DRAI V1 Medium-Length Story Benchmark (for 410M models)

Goals:
- Stories are ~300–500 tokens (fits in 2048 ctx)
- Multiple scattered facts to test working memory
- One-word answers to simplify extraction
- Robust correctness checks (substring + punctuation-free)
- Baseline vs DRAI side-by-side comparison
"""

import sys
import re
import random
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.drai import apply_drai_v1, get_v1_conservative_config, get_drai_v1_stats

# -------------------------------------------------------------
#  STORY GENERATOR
# -------------------------------------------------------------

NAMES = ["Alice", "Ben", "Cara", "David", "Ella", "Finn", "Grace"]
OBJECTS = ["book", "coin", "apple", "key", "ring", "map", "shell"]
COLORS = ["red", "blue", "green", "yellow", "black", "white"]
PLACES = ["forest", "cabin", "beach", "village", "garden"]

def generate_story():
    """Generate a ~350–450 token story with scattered facts."""
    name = random.choice(NAMES)
    obj = random.choice(OBJECTS)
    color = random.choice(COLORS)
    place = random.choice(PLACES)

    # Facts to retrieve
    answers = {
        "who": name,
        "object": obj,
        "color": color,
        "place": place,
    }

    paragraphs = []
    paragraphs.append(
        f"{name} was exploring the old {place} on a quiet morning. "
        f"They carried a small {obj}, which happened to be {color}. "
        f"The {place} was known to locals for its hidden paths."
    )

    # Fill story with fluff to create spacing
    for _ in range(8):
        p = (
            f"As {name} walked deeper into the {place}, they reflected on past journeys. "
            f"Birds called from overhead while sunlight pushed between the branches. "
            f"They stopped occasionally to examine stones or leaves, "
            f"but always kept the {color} {obj} close by."
        )
        paragraphs.append(p)

    story = "\n".join(paragraphs)
    tokens = story.split()
    if len(tokens) > 450:
        story = " ".join(tokens[:450])

    # Questions to ask
    questions = [
        (f"Who is the main character in the story?", "who"),
        (f"What object was the character carrying?", "object"),
        (f"What color was the object?", "color"),
        (f"Where is the story set?", "place"),
    ]

    return story, questions, answers


# -------------------------------------------------------------
#  ANSWER EXTRACTION (robust)
# -------------------------------------------------------------

def normalize(s: str):
    s = s.lower().strip()
    return re.sub(r"[^a-z0-9 ]+", "", s)

def answer_is_correct(generated, gold):
    """Robust correctness check."""
    g = normalize(generated)
    gold = normalize(gold)

    if gold in g:
        return True

    g_tokens = g.split()
    gold_tokens = gold.split()
    return all(tok in g_tokens for tok in gold_tokens)


# -------------------------------------------------------------
#  MODEL RUNNERS
# -------------------------------------------------------------

def ask(model, tok, story, question):
    prompt = story + "\n\nQ: " + question + "\nA:"
    inputs = tok(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen = tok.decode(outputs[0][inputs["input_ids"].shape[1]:],
                     skip_special_tokens=True)
    return gen.strip()


# -------------------------------------------------------------
#  BENCHMARK RUNNER
# -------------------------------------------------------------

def run_eval(model, tok, label):
    print(f"\n=== Evaluating {label} ===\n")
    correct = 0
    total = 0

    for i in range(20):
        story, questions, answers = generate_story()

        for q, key in questions:
            gold = answers[key]

            gen = ask(model, tok, story, q)
            ok = answer_is_correct(gen, gold)

            symbol = "✓" if ok else "✗"
            print(symbol, end="", flush=True)

            if ok:
                correct += 1
            total += 1
        print()

    acc = correct / total * 100
    print(f"\n{label} Accuracy: {acc:.1f}% ({correct}/{total})")
    return acc


# -------------------------------------------------------------
#  MAIN
# -------------------------------------------------------------

def main():
    model_name = "EleutherAI/pythia-410m"
    print("\nLoading model...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)

    # Baseline
    acc_base = run_eval(base, tok, "Baseline (no DRAI)")

    # DRAI model
    print("\nApplying DRAI V1...")
    drai_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    config = get_v1_conservative_config()
    config.burn_in_threshold = 50.0
    apply_drai_v1(drai_model, config)

    acc_drai = run_eval(drai_model, tok, "DRAI V1")

    print("\n=== Summary ===")
    print(f"Baseline: {acc_base:.1f}%")
    print(f"DRAI V1:  {acc_drai:.1f}%")
    print(f"Delta:     {acc_drai - acc_base:+.1f}%")


if __name__ == "__main__":
    main()
