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

Runs on a free-tier GPU. Trained and verified end-to-end on Colab's T4
(see **Results** below for actual loss numbers and output samples).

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

## Results

Trained on a free Colab T4 GPU, 3 epochs, ~34 training examples:

| Metric | Value |
|---|---|
| Trainable params | 2,162,688 / 496,195,456 (**0.44%**) |
| Train loss | 2.826 → 1.107 |
| Eval loss | 1.955 → **1.112** |
| Total train time | ~55 seconds |

Eval loss dropped every epoch while train loss dropped in step with it —
no sign of overfitting on this small dataset.

**Base model vs. fine-tuned, same prompt** (`"Break down the task of
launching a customer referral program"`):

```
BASE MODEL OUTPUT
1. Identify the target audience for the referral program.
2. Determine the incentives and rewards that will be offered to customers who refer new customers.
3. Create a referral link or QR code that links to the website where customers can sign up for the program.
4. Develop a marketing strategy to promote the referral program on social media platforms and through email campaigns.
5. Train staff members responsible for managing the referral program to ensure it is running smoothly.
6. Set up automated reminders to send out follow-up emails to customers who have signed up for the program.
7. Monitor the performance of the referral program regularly to identify areas for improvement and make necessary adjustments.

LoRA FINE-TUNED OUTPUT
Here's how I'd break that down:
1. Develop a clear referral incentive plan
2. Train your team on the new system
3. Set up tracking and reporting for success metrics
4. Launch the program with a phased rollout
5. Monitor and adjust based on performance
```

The fine-tune didn't teach the model new facts (that's what RAG is for) —
it shifted the model's *behavior*: shorter, more consistently-formatted
output that matches the exact response style in the training data, versus
the base model's more generic, verbose default. That's the realistic scope
of what fine-tuning changes, and the distinction is worth being explicit
about in an interview.

Full metrics: [`eval_metrics.json`](eval_metrics.json). Full side-by-side
output: [`demo_output.txt`](demo_output.txt).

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
