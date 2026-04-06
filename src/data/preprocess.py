"""
Download MedQA (USMLE) from HuggingFace and convert to Mistral instruction format.

MedQA bigbio schema:
  question: str
  choices: List[{"key": "A"|"B"|"C"|"D", "value": str}]
  answer_idx: "A"|"B"|"C"|"D"
  answer: str

Output JSONL schema (one JSON object per line):
  {
    "prompt":     "<s>[INST] ... [/INST]",
    "completion": "The answer is X. ...",
    "answer_key": "A",
    "question":   "...",
    "choices":    [...],
    "text":       "<prompt><completion>"   ← SFTTrainer reads this field
  }

Usage:
    python -m src.data.preprocess
    # or set DATA_OUTPUT_DIR env var to change output location
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm


# ── Mistral instruction template ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a medical expert trained on USMLE board exam questions. "
    "When given a clinical vignette or medical question with multiple-choice options, "
    "reason step-by-step and then state the single best answer."
)


def format_choices(choices: list[dict[str, str]]) -> str:
    """Convert list of choice dicts to a lettered option string."""
    return "\n".join(f"  {c['key']}. {c['value']}" for c in choices)


def build_prompt(question: str, choices: list[dict[str, str]]) -> str:
    """
    Build the [INST]...[/INST] user turn.
    Matches the Mistral-7B-Instruct prompt format exactly.
    """
    choices_text = format_choices(choices)
    user_content = (
        f"{question}\n\n"
        f"Options:\n{choices_text}\n\n"
        "Provide brief clinical reasoning, then state your final answer as a single letter."
    )
    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{user_content} [/INST]"
    )


def build_completion(answer_key: str, answer_text: str) -> str:
    """
    Build the model completion (the part the model should learn to generate).
    Ends with </s> so the model learns where to stop.
    """
    return (
        f"The answer is **{answer_key}**: {answer_text}. "
        f"This is the most appropriate choice based on the clinical presentation described."
        f" </s>"
    )


def process_example(example: dict[str, Any]) -> dict[str, Any] | None:
    """
    Convert one HuggingFace MedQA example to our JSONL format.
    Returns None for malformed examples (they are skipped).
    """
    try:
        question: str = example["question"]
        choices: list[dict] = example["choices"]      # [{"key": "A", "value": "..."}, ...]
        answer_key: str = example["answer_idx"]        # "A" | "B" | "C" | "D"
        answer_text: str = example["answer"]

        prompt = build_prompt(question, choices)
        completion = build_completion(answer_key, answer_text)
        full_text = prompt + completion

        return {
            "prompt": prompt,
            "completion": completion,
            "answer_key": answer_key,
            "question": question,
            "choices": choices,
            # SFTTrainer reads the "text" field by default when dataset_text_field="text"
            "text": full_text,
        }
    except (KeyError, TypeError) as exc:
        print(f"[WARN] Skipping malformed example: {exc}", file=sys.stderr)
        return None


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write a list of dicts as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✓ Wrote {len(records):,} records → {path}")


def main() -> None:
    output_dir = Path(os.getenv("DATA_OUTPUT_DIR", "data/processed"))

    print("=" * 60)
    print("  MedQA Preprocessing")
    print("  Dataset: bigbio/med_qa (med_qa_en_bigbio_qa)")
    print("=" * 60)
    print(f"\nLoading dataset from HuggingFace Hub...")

    # bigbio/med_qa with the med_qa_en_bigbio_qa config provides:
    # - Structured choices list with key/value dicts
    # - answer_idx field ("A", "B", "C", "D")
    # - English USMLE questions only
    dataset = load_dataset(
        "bigbio/med_qa",
        "med_qa_en_bigbio_qa",
        trust_remote_code=True,
    )

    print(f"\nDataset splits:")
    for split_name, split_data in dataset.items():
        print(f"  {split_name}: {len(split_data):,} examples")

    total_written = 0
    for split_name in ("train", "validation", "test"):
        if split_name not in dataset:
            print(f"\n[WARN] Split '{split_name}' not found — skipping")
            continue

        split = dataset[split_name]
        print(f"\nProcessing '{split_name}' ({len(split):,} examples)...")

        records = []
        for example in tqdm(split, desc=f"  Formatting {split_name}"):
            processed = process_example(example)
            if processed is not None:
                records.append(processed)

        skipped = len(split) - len(records)
        if skipped > 0:
            print(f"  [WARN] Skipped {skipped} malformed examples")

        write_jsonl(records, output_dir / f"{split_name}.jsonl")
        total_written += len(records)

    print(f"\n{'=' * 60}")
    print(f"  Preprocessing complete. Total records: {total_written:,}")
    print(f"  Output directory: {output_dir.resolve()}")
    print(f"{'=' * 60}")

    # Quick validation: read back first record and show it
    first_record_path = output_dir / "train.jsonl"
    if first_record_path.exists():
        with open(first_record_path, "r") as fh:
            first = json.loads(fh.readline())
        print("\nSample record (train[0]):")
        print(f"  answer_key : {first['answer_key']}")
        print(f"  text length: {len(first['text'])} characters")
        print(f"  prompt snippet: {first['prompt'][:120]}...")


if __name__ == "__main__":
    main()
