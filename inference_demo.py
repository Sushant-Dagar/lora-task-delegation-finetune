#!/usr/bin/env python3
"""
Side-by-side demo: base model vs LoRA-fine-tuned model on a held-out
task-delegation prompt. Useful for a README screenshot / interview demo.

Usage:
    python inference_demo.py --adapter_dir lora-out/final_adapter \
        --prompt "Break down the task of launching a customer referral program"
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a task-delegation assistant. Break the user's request into a "
    "clear, ordered list of actionable steps."
)


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    text = f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{prompt}\n<|assistant|>\n"
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    return decoded.split("<|assistant|>")[-1].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter_dir", default="lora-out/final_adapter")
    parser.add_argument(
        "--prompt",
        default="Break down the task of launching a customer referral program",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    print("=" * 60)
    print("BASE MODEL OUTPUT")
    print("=" * 60)
    print(generate(base_model, tokenizer, args.prompt))

    fine_tuned = PeftModel.from_pretrained(base_model, args.adapter_dir)

    print("\n" + "=" * 60)
    print("LoRA FINE-TUNED OUTPUT")
    print("=" * 60)
    print(generate(fine_tuned, tokenizer, args.prompt))


if __name__ == "__main__":
    main()
