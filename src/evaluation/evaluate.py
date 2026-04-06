"""
Evaluate USMLE multiple-choice accuracy on the test set.

Modes:
  --mode base   → evaluate Mistral-7B-Instruct-v0.2 baseline (no LoRA)
  --mode lora   → evaluate with LoRA adapter loaded and merged
  --mode both   → run both and print a before/after comparison table

Strategy:
  - Greedy decoding (do_sample=False) for reproducibility
  - Extract answer letter A-D from model output using regex
  - We take the LAST letter match — models often mention options
    during reasoning before committing to a final answer

Usage:
    # Full evaluation (both modes)
    python -m src.evaluation.evaluate --mode both

    # Quick smoke test (100 samples)
    python -m src.evaluation.evaluate --mode lora --max_samples 100

    # Base model only
    python -m src.evaluation.evaluate --mode base
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# Regex to find an answer letter in model output
ANSWER_PATTERN = re.compile(r"\b([A-D])\b", re.IGNORECASE)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_test_records(path: str, max_samples: int | None = None) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if max_samples is not None:
        records = records[:max_samples]
    return records


# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer_letter(text: str) -> str | None:
    """
    Extract the last capital letter A-D from the model output.
    Taking the LAST match handles cases where the model mentions options
    during reasoning (e.g., "Option A is plausible, but B is more likely...")
    before committing to a final answer.
    """
    matches = ANSWER_PATTERN.findall(text)
    return matches[-1].upper() if matches else None


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    model_name: str,
    adapter_path: str | None = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load model in 4-bit quantization, optionally with LoRA adapter merged.
    Merging the adapter (merge_and_unload) gives faster inference vs. keeping
    adapter weights separate.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    if adapter_path:
        print(f"  Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        # Merge adapter weights into base model for faster inference
        model = model.merge_and_unload()
        print("  Adapter merged into base model.")

    model.eval()
    return model, tokenizer


# ── Core evaluation loop ──────────────────────────────────────────────────────

def evaluate(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    test_records: list[dict],
    max_new_tokens: int = 64,
) -> dict:
    """
    Run greedy decoding on each test record and measure letter accuracy.
    Returns a dict with accuracy, counts, and per-example details.
    """
    correct = 0
    total = 0
    details = []

    for record in tqdm(test_records, desc="  Evaluating"):
        prompt: str = record["prompt"]
        gold: str = record["answer_key"].upper()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,        # greedy — reproducible
                temperature=1.0,        # ignored when do_sample=False
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens (skip the prompt)
        new_token_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        decoded: str = tokenizer.decode(new_token_ids, skip_special_tokens=True)

        predicted = extract_answer_letter(decoded)
        is_correct = (predicted == gold) if predicted else False
        correct += int(is_correct)
        total += 1

        details.append({
            "question": record.get("question", ""),
            "gold": gold,
            "predicted": predicted,
            "correct": is_correct,
            "model_output": decoded,
        })

    accuracy = correct / total if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "unanswered": sum(1 for d in details if d["predicted"] is None),
        "details": details,
    }


# ── Results display ───────────────────────────────────────────────────────────

def print_comparison_table(
    base_result: dict | None,
    lora_result: dict | None,
) -> None:
    print("\n" + "=" * 62)
    print("  USMLE Test Set — Accuracy Before vs After QLoRA Fine-tuning")
    print("=" * 62)
    print(f"  {'Model':<38} {'Accuracy':>8}  {'Correct/Total':>14}")
    print("-" * 62)

    if base_result:
        acc = base_result["accuracy"]
        c, t = base_result["correct"], base_result["total"]
        print(f"  {'Mistral-7B-Instruct-v0.2 (base)':<38} {acc:>7.1%}  {c}/{t:>12}")

    if lora_result:
        acc = lora_result["accuracy"]
        c, t = lora_result["correct"], lora_result["total"]
        print(f"  {'Mistral-7B-Instruct-v0.2 + QLoRA':<38} {acc:>7.1%}  {c}/{t:>12}")

    if base_result and lora_result:
        delta = lora_result["accuracy"] - base_result["accuracy"]
        sign = "+" if delta >= 0 else ""
        print("-" * 62)
        print(f"  {'Improvement':<38} {sign}{delta:>7.1%}")

    print("=" * 62)
    print("  Human passing threshold: ~60%")
    print("=" * 62 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate USMLE MCQ accuracy")
    parser.add_argument(
        "--mode",
        choices=["base", "lora", "both"],
        default="both",
        help="Which model(s) to evaluate",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="outputs/mistral-medqa-qlora/final_adapter",
        help="Path to LoRA adapter weights (used when mode=lora or mode=both)",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="data/processed/test.jsonl",
        help="Path to preprocessed test JSONL",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.2",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/evaluation_results.json",
        help="Where to save evaluation results JSON",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit test samples for faster eval. None = use all (~1273 samples)",
    )
    args = parser.parse_args()

    # Load test set
    print(f"Loading test set from: {args.test_data}")
    test_records = load_test_records(args.test_data, max_samples=args.max_samples)
    print(f"  Test set size: {len(test_records):,}")

    results: dict[str, dict] = {}

    # Evaluate base model
    if args.mode in ("base", "both"):
        print("\n--- Evaluating BASE model (no LoRA) ---")
        model, tokenizer = load_model_and_tokenizer(args.model_name, adapter_path=None)
        results["base"] = evaluate(model, tokenizer, test_records)
        # Free VRAM before loading LoRA model
        del model
        torch.cuda.empty_cache()

    # Evaluate LoRA model
    if args.mode in ("lora", "both"):
        print("\n--- Evaluating LoRA fine-tuned model ---")
        model, tokenizer = load_model_and_tokenizer(
            args.model_name,
            adapter_path=args.adapter_path,
        )
        results["lora"] = evaluate(model, tokenizer, test_records)
        del model
        torch.cuda.empty_cache()

    # Print comparison table
    print_comparison_table(results.get("base"), results.get("lora"))

    # Save results (without per-example details to keep file size small)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "details"}
        for k, v in results.items()
    }
    with open(output_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
