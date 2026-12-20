# -----------------------------------
# Running SFT at a small scale (v1.1)
# -----------------------------------
import math, random, time, torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- settings ----------------
MODEL = "HuggingFaceTB/SmolLM2-135M"     # the BASE model for testing
N_EXAMPLES = 20000                      
MAX_LEN = 1024
N_VAL = 100                              # held-out conversations for validation loss
BATCH = 2            # sequences per forward pass
ACCUM = 8            # gradient accumulation -> effective batch size = BATCH * ACCUM
LR = 1e-4
OUT_DIR = "out/sft-135m-v1.1"
torch.manual_seed(0); random.seed(0)

# ---------------- tokenizer and model ----------------
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")  # same vocab + chat template
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()   # fp32 master weights

# saves VRAM: keeps only some activations and recomputes the rest during the backward pass
if hasattr(model, "activation_checkpointing_enable"):
    model.activation_checkpointing_enable()
else:
    model.gradient_checkpointing_enable()
model.config.use_cache = False

START = tok.convert_tokens_to_ids("<|im_start|>")
END = tok.convert_tokens_to_ids("<|im_end|>")
ASST = tok("assistant\n", add_special_tokens=False)["input_ids"]

def build(messages):
    text = tok.apply_chat_template(messages, tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i] == START and ids[i+1:i+1+len(ASST)] == ASST:
            j = i + 1 + len(ASST)
            while j < len(ids):
                labels[j] = ids[j]
                if ids[j] == END:
                    break
                j += 1
            i = j
        i += 1
    return ids, labels

# ---------------- data ----------------
ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=f"train[:{N_EXAMPLES}]")
examples = []
for ex in ds:
    ids, labels = build(ex["messages"])
    if len(ids) <= MAX_LEN:                  # drop too-long ones instead of cutting answers
        examples.append((ids, labels))
print(f"kept {len(examples)} / {len(ds)} examples")

# shuffle once, then split off a validation set the model never trains on
random.shuffle(examples)
val_examples, examples = examples[:N_VAL], examples[N_VAL:]
print(f"train: {len(examples)} | val: {len(val_examples)}")

def collate(batch):
    longest = max(len(ids) for ids, _ in batch)    # pad according to the longest in this batch
    input_ids, labels, mask = [], [], []
    for ids, lab in batch:
        pad = longest - len(ids)
        input_ids.append(ids + [tok.pad_token_id] * pad)
        labels.append(lab + [-100] * pad)    # padding is never graded
        mask.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids).cuda(),
            torch.tensor(labels).cuda(),
            torch.tensor(mask).cuda())

def compute_loss(input_ids, labels, mask):
    # forward pass with autocast for mixed precision
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=input_ids, attention_mask=mask).logits
    # shift: position t predicts token t+1
    logits = logits[:, :-1].float()
    targets = labels[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=-100)

# ---------------- validation loss ----------------
def val_loss():
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_examples), BATCH):
            ids, labs, m = collate(val_examples[i:i+BATCH])
            total += compute_loss(ids, labs, m).item()
            n += 1
    model.train()
    return total / n

# ---------------- quick chat test ----------------
PROMPTS = ["What is the capital of France?", "Write a haiku about rain.", "Who are you?"]

def chat(prompt):
    model.eval(); model.config.use_cache = True
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=False,
                             eos_token_id=END, pad_token_id=tok.pad_token_id)
    model.train(); model.config.use_cache = False
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

print("\n===== BEFORE SFT =====")
for p in PROMPTS:
    print(f">>> {p}\n{chat(p)}\n")
val_before = val_loss()
print(f"val loss before: {val_before:.3f}")

# ---------------- optimizer and schedule ----------------
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
total_steps = math.ceil(len(examples) / (BATCH * ACCUM))
warmup = max(1, int(0.05 * total_steps))

def lr_at(step):
    if step < warmup:
        return LR * (step + 1) / warmup                       # linear warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return LR * 0.5 * (1 + math.cos(math.pi * progress))     # cosine decay

scaler = torch.amp.GradScaler("cuda")   # fp16: scale loss before backward, unscale grads before the update

# ---------------- training loop ----------------
model.train()
batches = [examples[i:i+BATCH] for i in range(0, len(examples), BATCH)]
step = 0
micro_losses, update_losses = [], []    # for a smoothed loss
tokens_seen, t0 = 0, time.time()        # for tokens/sec and elapsed time

for b_idx, batch in enumerate(batches):
    input_ids, labels, mask = collate(batch)
    loss = compute_loss(input_ids, labels, mask)

    micro_losses.append(loss.item())
    tokens_seen += mask.sum().item()

    # scale the loss and add this micro-batch's gradients to .grad
    scaler.scale(loss / ACCUM).backward()

    # time to update the model parameters after ACCUM micro-batches
    if (b_idx + 1) % ACCUM == 0:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)                      # learning rate from the schedule
        scaler.unscale_(opt)                           # back to true gradient size
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap the total gradient size
        scaler.step(opt)                               # AdamW update (skipped if inf/NaN)
        scaler.update()                                # adjust the scale factor
        opt.zero_grad(set_to_none=True)
        step += 1

        update_losses.append(sum(micro_losses) / len(micro_losses))
        micro_losses = []

        if step % 10 == 0:
            recent = update_losses[-10:]
            elapsed = time.time() - t0
            print(f"step {step}/{total_steps} | avg loss {sum(recent)/len(recent):.3f} | "
                  f"lr {lr_at(step):.2e} | {tokens_seen/elapsed:.0f} tok/s | "
                  f"{elapsed/60:.1f} min | vram {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

print(f"\ntraining time: {(time.time() - t0)/60:.1f} min | tokens processed: {tokens_seen:,}")

print("\n===== AFTER SFT =====")
for p in PROMPTS:
    print(f">>> {p}\n{chat(p)}\n")
val_after = val_loss()
print(f"val loss before: {val_before:.3f} | after: {val_after:.3f}")

model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"saved to {OUT_DIR}")