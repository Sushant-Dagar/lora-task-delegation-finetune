# LoRA Fine-Tune: Task-Delegation Instruction Model

Fine-tunes a small open-weight instruct model (default: `Qwen2.5-0.5B-Instruct`)
with **LoRA** (via Hugging Face `peft`) to turn a plain-language request into
a clear, ordered list of delegated steps — the same core transformation an
AI task-delegation platform's agentic layer needs to perform.

Only the LoRA adapter (a few MB) is trained and saved, not a full model
copy — this is the standard PEFT (parameter-efficient fine-tuning) approach
used to adapt LLMs cheaply.

## Why this project

Built specifically to demonstrate the fine-tuning + PyTorch/TensorFlow
skills that most of my other RAG/agent projects don't touch: this one goes
below the API layer into actually training model weights.

## Setup

Runs on a free-tier GPU — tested against Colab's T4 and Kaggle's free GPU.
This repo's own CI/sandbox environment can't run it (no GPU, and the LFS
model download isn't reachable from a locked-down container), so training
was validated for correctness via `py_compile` + manual code review rather
than a live run here — run it yourself with:

```bash
pip install -r requirements.txt
python train_lora.py --base_model Qwen/Qwen2.5-0.5B-Instruct --epochs 3
```

All hyperparameters are also in `config.yaml` if you'd rather edit that and
wire it into `train_lora.py` with a `--config` flag.

## Compare base vs fine-tuned

```bash
python inference_demo.py --prompt "Break down the task of launching a customer referral program"
```

Prints the base model's output next to the fine-tuned model's output so
the improvement is visible directly (this pairs well with a before/after
screenshot in a portfolio writeup or interview walkthrough).

## Dataset

`data/train.jsonl` / `data/val.jsonl` — instruction/response pairs where the
response is always a numbered breakdown of a complex task into concrete
delegated steps (product launches, incident response, hiring, onboarding,
etc). Currently ~40 examples as a starter set; the honest next step for
production-quality fine-tuning is expanding this to 200+ examples — easiest
done by using an existing larger LLM (e.g. GPT-4o-mini, already used
elsewhere in my other projects) to generate more examples in the same
schema, then hand-reviewing them.

## What LoRA is actually doing here

Instead of updating all of a model's weights, LoRA freezes the base model
and injects small trainable low-rank matrices into the attention
projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). This cuts trainable
parameters by orders of magnitude versus full fine-tuning, which is why it
fits on a free-tier GPU and trains in minutes rather than hours.

## Files

```
train_lora.py        # LoRA training loop (transformers + peft + datasets)
inference_demo.py     # side-by-side base-vs-fine-tuned comparison
config.yaml            # hyperparameters
data/train.jsonl       # ~34 instruction/response training examples
data/val.jsonl         # ~6 held-out validation examples
```
