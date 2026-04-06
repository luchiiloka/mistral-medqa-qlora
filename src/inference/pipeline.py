"""
Local inference pipeline — load LoRA adapter, merge weights, run generation.

Used for manual testing of the fine-tuned model before deploying the Gradio app.
The full merged model requires ~14 GB VRAM — this works on Colab T4 in 4-bit mode.

Usage:
    python -m src.inference.pipeline \\
        --prompt "A 45-year-old man presents with chest pain radiating to the jaw..."

    # Interactive mode
    python -m src.inference.pipeline --interactive
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "You are a medical expert trained on USMLE board exam questions. "
    "When given a clinical vignette or medical question with multiple-choice options, "
    "reason step-by-step and then state the single best answer."
)


def build_prompt(user_message: str) -> str:
    """Format user message into Mistral [INST]...[/INST] template."""
    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{user_message} [/INST]"
    )


class MedQAPipeline:
    """
    Inference pipeline for the fine-tuned MedQA model.

    Args:
        base_model:    HuggingFace model name or local path
        adapter_path:  Path to LoRA adapter weights (None = use base model only)
        load_in_4bit:  Use 4-bit quantization (required for T4)
    """

    def __init__(
        self,
        base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
    ):
        print(f"Loading model: {base_model}")
        if adapter_path:
            print(f"LoRA adapter: {adapter_path}")

        bnb_config = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            if load_in_4bit
            else None
        )

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            # Merge adapter weights for faster inference
            # (adds adapter deltas into base weights, removes PEFT wrapper)
            self.model = self.model.merge_and_unload()
            print("Adapter merged.")

        self.model.eval()
        print("Model ready.\n")

    def generate(
        self,
        user_message: str,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        do_sample: bool = True,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate a response to the user message.

        Args:
            user_message:   Clinical question or USMLE vignette
            max_new_tokens: Maximum tokens to generate
            temperature:    Sampling temperature (lower = more deterministic)
            do_sample:      Use sampling; set False for greedy decoding
            top_p:          Nucleus sampling cutoff

        Returns:
            Generated text (without the prompt)
        """
        prompt = build_prompt(user_message)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,  # Mild penalty to reduce repetitive output
            )

        # Decode only the newly generated tokens — skip the prompt
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="MedQA inference pipeline")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Medical question to answer",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="outputs/mistral-medqa-qlora/final_adapter",
        help="Path to LoRA adapter weights",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.2",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive REPL mode",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
    )
    args = parser.parse_args()

    pipe = MedQAPipeline(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
    )

    if args.interactive:
        print("Interactive mode — type 'quit' to exit\n")
        while True:
            question = input("Question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            response = pipe.generate(question, max_new_tokens=args.max_new_tokens)
            print(f"\nAnswer:\n{response}\n")
            print("-" * 60)

    elif args.prompt:
        response = pipe.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"\nResponse:\n{response}")

    else:
        # Run a built-in demo question
        demo_question = (
            "A 55-year-old man with type 2 diabetes presents with polyuria and polydipsia. "
            "His HbA1c is 9.8%. He is currently on metformin 1000mg twice daily. "
            "Which medication should be added to improve glycemic control with the lowest "
            "risk of hypoglycemia?\n\n"
            "Options:\n"
            "  A. Glipizide\n"
            "  B. Insulin glargine\n"
            "  C. Sitagliptin\n"
            "  D. Pioglitazone"
        )
        print(f"Demo question:\n{demo_question}\n")
        response = pipe.generate(demo_question, max_new_tokens=args.max_new_tokens)
        print(f"Response:\n{response}")


if __name__ == "__main__":
    main()
