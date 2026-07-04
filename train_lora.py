#!/usr/bin/env python3
"""
LoRA fine-tune of a small open-weight instruct model on a task-delegation
instruction dataset (breaking a complex request into actionable steps --
the same shape of problem as an AI task-delegation platform's agentic core).

Run on a free-tier GPU (Colab T4 / Kaggle). Base model defaults to a small
instruct model that fits comfortably in 16GB VRAM with LoRA + bf16/fp16.

Usage:
    python train_lora.py --base_model Qwen/Qwen2.5-0.5B-Instruct --epochs 3

Only the LoRA adapter weights are saved (a few MB), not a full model copy.
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

PROMPT_TEMPLATE = (
    "<|system|>\nYou are a task-delegation assistant. Break the user's "
    "request into a clear, ordered list of actionable steps.\n"
    "<|user|>\n{instruction}\n"
    "<|assistant|>\n{response}"
)


def build_dataset(tokenizer, train_path: str, val_path: str, max_len: int = 512):
    data_files = {"train": train_path, "validation": val_path}
    ds = load_dataset("json", data_files=data_files)

    def format_and_tokenize(example):
        text = PROMPT_TEMPLATE.format(
            instruction=example["instruction"], response=example["response"]
        ) + tokenizer.eos_token
        tokenized = tokenizer(
            text, truncation=True, max_length=max_len, padding="max_length"
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    return ds.map(format_and_tokenize, remove_columns=["instruction", "response"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--train_path", default="data/train.jsonl")
    parser.add_argument("--val_path", default="data/val.jsonl")
    parser.add_argument("--output_dir", default="lora-out")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    args = parser.parse_args()

    print(f"Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = build_dataset(tokenizer, args.train_path, args.val_path)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        load_best_model_at_end=True,
        report_to="none",
        bf16=torch.cuda.is_available(),
    )

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
    )

    trainer.train()

    adapter_dir = Path(args.output_dir) / "final_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")

    metrics = trainer.evaluate()
    with open(Path(args.output_dir) / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
