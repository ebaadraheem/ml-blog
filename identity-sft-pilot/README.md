# Identity SFT pilot

Can a small language model learn its own name through supervised fine-tuning (SFT), or does it only read the name from the system prompt?

This is the code for the blog post *Who am I without the prompt? Giving a small model an identity with SFT*. It fine-tunes [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) on [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) with a hand-written PyTorch training loop, and tries to teach the model that it is called "Raheem-1".

## Results

Each model was asked 8 identity questions, with and without its name in the system prompt. Four of the questions never appeared in the identity training data. The score is how many answers contained the name.

| Model | Default system prompt in training | Identity chats | Name in prompt | Neutral prompt |
|---|---|---|---|---|
| Baseline | Names the model "SmolLM" | 0 | 1/8 | 0/8 |
| v1 | Names the model "Raheem-1" | 100 | 8/8 | **0/8** |
| v2 | Neutral, no name | 120 | 6/8 | **6/8** |

When the name was in the prompt of every identity chat (v1), the model learned to copy it from there. When most identity chats had no name in the prompt (v2), it kept its name without the prompt.

This is a small test: one model size, one run per version and 8 questions. v2 also changed the wording of the answers and added two questions, so the prompt is not the only difference from v1.

## Files

| Script | Purpose | Saves to | Version in the post |
|---|---|---|---|
| `scripts/prepare_sft.py` | Shows which tokens of a chat are trained on (only the assistant's replies) | – | – |
| `scripts/train_baseline.py` | Trains the baseline | `out/sft-135m-v1.1` | 1 |
| `scripts/train_v1_name_in_prompt.py` | Trains v1 | `out/sft-135m-v2` | 2 |
| `scripts/train_v2_mixed_prompts.py` | Trains v2 | `out/sft-135m-v3` | 3 |
| `scripts/identity_compare.py` | Compares the baseline and v1 under their default prompt and a neutral one | – | – |

**The folder names in `out/` are one number ahead of the script names.** They, and the comments inside the scripts, use the original numbering (v1.1, v2, v3).

## Setup

You need Python 3.12 and an NVIDIA GPU. The runs were done on a 6 GB card.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The base model, tokenizer and dataset download from Hugging Face on first use.

## Run

Run everything from the project root, because the scripts use relative `out/` paths.

```bash
python scripts/prepare_sft.py               # optional: see the label masking

python scripts/train_baseline.py            # about 20 minutes each on the 6 GB GPU
python scripts/train_v1_name_in_prompt.py
python scripts/train_v2_mixed_prompts.py

python scripts/identity_compare.py          # needs the baseline and v1 models
```

Each training script overwrites its own folder in `out/`, which takes about 520 MB.

Where to find the scores:

- **Baseline and v1:** the output of `identity_compare.py`. It only counts "Raheem-1", so it reports 0/8 for the baseline with its default prompt. The 1/8 in the table is the one answer that says "SmolLM".
- **v2:** the identity test that `train_v2_mixed_prompts.py` prints when training ends. Add up the "seen" and "NOT seen" scores for each prompt.

The two scripts word the neutral prompt slightly differently: "You are a helpful assistant." in `identity_compare.py`, and "You are a helpful AI assistant." in v2.

## Training setup

All three models use the same settings:

| Setting | Value |
|---|---|
| Data | First 20,000 chats, keeping those of 1,024 tokens or fewer (about 11,000) |
| Validation | 100 held-out chats |
| Epochs | 1 |
| Batch size | 2, with 8 gradient accumulation steps (16 effective) |
| Optimizer | AdamW, learning rate 1e-4, 5% warmup, then cosine decay |
| Precision | fp32 weights with fp16 autocast |
| Memory | Gradient checkpointing |
| Seed | 0 |

Chats that already have a system prompt keep it. The default prompt is only added to the others.
