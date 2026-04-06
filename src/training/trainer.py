"""
QLoRA fine-tuning of Mistral-7B-Instruct-v0.2 on MedQA (USMLE).

Design decisions for T4 16 GB VRAM:
  - 4-bit NF4 quantization via bitsandbytes
  - paged_adamw_8bit optimizer (avoids OOM spikes on optimizer states)
  - gradient_checkpointing=True (recompute activations, save ~40% activation VRAM)
  - per_device_train_batch_size=1, gradient_accumulation_steps=16
  - max_seq_length=512 (768 would push VRAM to ~14.5 GB — risky on T4)
  - fp16=True (T4 supports fp16 tensor cores; NOT bf16 — that needs Ampere)
  - No Flash Attention 2 — T4 is Turing (sm_75); FA2 requires Ampere (sm_80+)

Usage:
    python -m src.training.trainer
    # or with custom config paths:
    python -m src.training.trainer \\
        --training_config configs/training_config.yaml \\
        --lora_config configs/lora_config.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

load_dotenv()


# ── Config helpers ────────────────────────────────────────────────────────────

def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


# ── Tokenizer ─────────────────────────────────────────────────────────────────

def get_tokenizer(model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=False,
        # padding_side="right" is required for SFTTrainer with causal LM —
        # left-padding causes loss to be computed on padding tokens
        padding_side="right",
    )
    # Mistral-7B-Instruct does not ship with a pad token; use eos as pad
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


# ── 4-bit quantization ────────────────────────────────────────────────────────

def get_bnb_config(cfg: dict) -> BitsAndBytesConfig:
    q = cfg["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        # T4 MUST use float16 here — bfloat16 silently falls back to float32
        # on Turing GPUs, wasting VRAM
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],          # "nf4"
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],  # True
    )


# ── Model loading ─────────────────────────────────────────────────────────────

def load_base_model(model_name: str, bnb_config: BitsAndBytesConfig) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",       # bitsandbytes handles GPU layer placement
        trust_remote_code=False,
        torch_dtype=torch.float16,
        # IMPORTANT: Do NOT pass attn_implementation="flash_attention_2"
        # Flash Attention 2 requires CUDA compute capability >= 8.0 (Ampere).
        # T4 is compute capability 7.5 (Turing). Using FA2 here causes an error.
    )

    # prepare_model_for_kbit_training:
    # 1. Casts layer norms to float32 (prevents NaN during training)
    # 2. Enables gradient checkpointing on the model
    # 3. Makes the embedding layer require grad
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    # KV cache is incompatible with gradient checkpointing — must disable
    model.config.use_cache = False

    return model


# ── LoRA injection ────────────────────────────────────────────────────────────

def apply_lora(model: AutoModelForCausalLM, lora_cfg_path: str | Path) -> AutoModelForCausalLM:
    lora_cfg = load_yaml(lora_cfg_path)["lora"]

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_cfg["target_modules"],
    )

    model = get_peft_model(model, peft_config)

    # Print trainable parameter count — should be ~0.5-1% of total params
    model.print_trainable_parameters()

    return model


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_processed_dataset(data_dir: str):
    data_files = {
        "train": str(Path(data_dir) / "train.jsonl"),
        "validation": str(Path(data_dir) / "validation.jsonl"),
    }
    return load_dataset("json", data_files=data_files)


# ── Training arguments ────────────────────────────────────────────────────────

def build_training_args(cfg: dict, output_dir: str) -> TrainingArguments:
    t = cfg["training"]
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],   # 1
        per_device_eval_batch_size=t["per_device_eval_batch_size"],     # 1
        gradient_accumulation_steps=t["gradient_accumulation_steps"],   # 16
        learning_rate=float(t["learning_rate"]),                         # 2e-4
        weight_decay=t["weight_decay"],
        warmup_ratio=t["warmup_ratio"],
        lr_scheduler_type=t["lr_scheduler_type"],                        # cosine
        optim=t["optim"],                                                # paged_adamw_8bit
        fp16=True,   # Explicitly True for T4 — do not read from YAML to prevent bf16 mistake
        bf16=False,
        gradient_checkpointing=t["gradient_checkpointing"],
        dataloader_num_workers=t["dataloader_num_workers"],              # 0
        save_strategy=t["save_strategy"],
        evaluation_strategy=t["evaluation_strategy"],
        load_best_model_at_end=t["load_best_model_at_end"],
        metric_for_best_model=t["metric_for_best_model"],
        greater_is_better=t["greater_is_better"],
        logging_steps=t["logging_steps"],
        report_to=t["report_to"],                                        # "wandb"
        seed=t["seed"],
        push_to_hub=False,          # We push manually after training completes
        dataloader_pin_memory=False, # Colab system RAM is limited
        group_by_length=True,        # Group similar-length sequences → less padding waste
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main(
    training_config_path: str = "configs/training_config.yaml",
    lora_config_path: str = "configs/lora_config.yaml",
) -> None:
    cfg = load_yaml(training_config_path)
    model_name: str = cfg["model"]["name"]
    max_seq_length: int = cfg["model"]["max_seq_length"]
    output_dir: str = cfg["training"]["output_dir"]
    data_dir: str = cfg["data"]["output_dir"]

    print("=" * 60)
    print("  QLoRA Fine-tuning: Mistral-7B on MedQA")
    print("=" * 60)
    print(f"  Model         : {model_name}")
    print(f"  Max seq len   : {max_seq_length}")
    print(f"  Output dir    : {output_dir}")
    print(f"  Data dir      : {data_dir}")

    # Step 1 — Tokenizer
    print("\n[1/7] Loading tokenizer...")
    tokenizer = get_tokenizer(model_name)

    # Step 2 — Quantization config
    bnb_config = get_bnb_config(cfg)

    # Step 3 — Load model in 4-bit
    print("[2/7] Loading model in 4-bit NF4 quantization...")
    print("      (This downloads ~4 GB from HuggingFace Hub on first run)")
    model = load_base_model(model_name, bnb_config)
    used_gb = torch.cuda.memory_allocated() / 1e9
    print(f"      VRAM used after model load: {used_gb:.1f} GB")

    # Step 4 — LoRA injection
    print("[3/7] Applying LoRA adapters...")
    model = apply_lora(model, lora_config_path)

    # Step 5 — Dataset
    print("[4/7] Loading processed dataset...")
    dataset = load_processed_dataset(data_dir)
    print(f"      Train: {len(dataset['train']):,} | Validation: {len(dataset['validation']):,}")

    # Step 6 — Build training args
    print("[5/7] Building training arguments...")
    training_args = build_training_args(cfg, output_dir)

    # Step 7 — SFTTrainer
    # dataset_text_field="text" tells SFTTrainer to use the pre-formatted
    # "text" column (prompt + completion) from our JSONL files.
    # packing=False keeps each example as its own sequence for cleaner evaluation.
    print("[6/7] Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
    )

    # Step 8 — Train
    print("[7/7] Starting training...")
    print(f"      Estimated time on T4: ~2-3 hours for 3 epochs\n")
    trainer.train()

    # Step 9 — Save adapter weights
    adapter_path = Path(output_dir) / "final_adapter"
    print(f"\nSaving LoRA adapter to: {adapter_path}")
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"Adapter saved. Size: ~80 MB (vs ~14 GB for full model)")

    # Step 10 — Optional HuggingFace Hub push
    hf_repo = os.getenv("HF_ADAPTER_REPO")
    hf_token = os.getenv("HF_TOKEN")
    if hf_repo and hf_token:
        print(f"\nPushing adapter to HuggingFace Hub: {hf_repo}")
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_folder(
            folder_path=str(adapter_path),
            repo_id=hf_repo,
            repo_type="model",
            token=hf_token,
        )
        tokenizer.push_to_hub(hf_repo, token=hf_token)
        print(f"  ✓ Adapter available at: https://huggingface.co/{hf_repo}")
    else:
        print("\nHF_ADAPTER_REPO or HF_TOKEN not set — skipping Hub push.")
        print("To push manually, set both in .env and run:")
        print("  python -c \"from huggingface_hub import HfApi; ...\"")

    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Adapter weights: {adapter_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for MedQA")
    parser.add_argument(
        "--training_config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training YAML config",
    )
    parser.add_argument(
        "--lora_config",
        type=str,
        default="configs/lora_config.yaml",
        help="Path to LoRA YAML config",
    )
    args = parser.parse_args()
    main(
        training_config_path=args.training_config,
        lora_config_path=args.lora_config,
    )
