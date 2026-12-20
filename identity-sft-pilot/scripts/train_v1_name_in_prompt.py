# -----------------------------------
# Running SFT at a small scale (v2: identity experiment)
# Changes from v1.1 (everything else kept identical for a fair comparison):
#   - custom SYSTEM prompt added to every conversation that has none
#   - the chat template's default system prompt replaced with SYSTEM (inference matches training)
#   - ~100 explicit identity conversations mixed into the training data
#   - identity test at the end, including questions NOT seen in training
# -----------------------------------
import math, random, time, torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- settings ----------------
MODEL = "HuggingFaceTB/SmolLM2-135M"     # the BASE model for testing
N_EXAMPLES = 20000
MAX_LEN = 1024
N_VAL = 100
BATCH = 2
ACCUM = 8
LR = 1e-4                                # same as v1.1, so only the identity changes differ
OUT_DIR = "out/sft-135m-v2"
torch.manual_seed(0); random.seed(0)

# ---------------- identity ----------------
NAME = "Raheem-1"                        # change to any name you like
SYSTEM = f"You are {NAME}, a helpful AI assistant trained by Ebaad Raheem."
OLD_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

ID_QUESTIONS = [
    "Who are you?", "What is your name?", "Who created you?", "Who made you?",
    "Are you ChatGPT?", "Introduce yourself.", "What model are you?",
    "Who trained you?", "Are you SmolLM?", "What are you?",
]
ID_ANSWERS = [
    f"I'm {NAME}, a small AI assistant trained by Ebaad Raheem. How can I help you?",
    f"My name is {NAME}. I'm an AI assistant created by Ebaad Raheem.",
    f"I'm {NAME}, an AI assistant built by Ebaad Raheem as a learning project.",
    f"I am {NAME}, an AI assistant. Ebaad Raheem trained me. What can I do for you?",
]
# questions never used in training: tests whether the identity generalizes
ID_TEST_UNSEEN = [
    "Tell me about yourself.", "What should I call you?",
    "Which company or person built you?", "Are you a human?",
]

# ---------------- tokenizer and model ----------------
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if OLD_SYSTEM in tok.chat_template:
    tok.chat_template = tok.chat_template.replace(OLD_SYSTEM, SYSTEM)
    print("chat template: default system prompt replaced")
else:
    print("WARNING: default system prompt not found in chat template; check it manually")

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()
if hasattr(model, "activation_checkpointing_enable"):
    model.activation_checkpointing_enable()
else:
    model.gradient_checkpointing_enable()
model.config.use_cache = False

START = tok.convert_tokens_to_ids("<|im_start|>")
END = tok.convert_tokens_to_ids("<|im_end|>")
ASST = tok("assistant\n", add_special_tokens=False)["input_ids"]

def build(messages):
    # add our system prompt only where the conversation has none
    # (conversations with their own system prompt keep it, so system-prompt following is still learned)
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": SYSTEM}] + list(messages)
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
    if len(ids) <= MAX_LEN:
        examples.append((ids, labels))
print(f"kept {len(examples)} / {len(ds)} examples")

random.shuffle(examples)
val_examples, examples = examples[:N_VAL], examples[N_VAL:]   # same kind of val set as v1.1

# identity examples go into TRAINING only (val stays comparable with v1.1)
identity = [[{"role": "user", "content": q},
             {"role": "assistant", "content": random.choice(ID_ANSWERS)}]
            for q in ID_QUESTIONS for _ in range(10)]        # 100 conversations
for msgs in identity:
    examples.append(build(msgs))
random.shuffle(examples)
print(f"train: {len(examples)} (incl. {len(identity)} identity) | val: {len(val_examples)}")

def collate(batch):
    longest = max(len(ids) for ids, _ in batch)
    input_ids, labels, mask = [], [], []
    for ids, lab in batch:
        pad = longest - len(ids)
        input_ids.append(ids + [tok.pad_token_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids).cuda(),
            torch.tensor(labels).cuda(),
            torch.tensor(mask).cuda())

def compute_loss(input_ids, labels, mask):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=input_ids, attention_mask=mask).logits
    logits = logits[:, :-1].float()
    targets = labels[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=-100)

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

# ---------------- chat and identity tests ----------------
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

def identity_test():
    for label, qs in [("seen in training", ID_QUESTIONS[:4]), ("NOT seen in training", ID_TEST_UNSEEN)]:
        hits = 0
        print(f"--- identity questions {label} ---")
        for q in qs:
            a = chat(q)
            ok = NAME.lower() in a.lower()
            hits += ok
            print(f"[{'OK' if ok else '--'}] {q}\n     {a.strip()[:150]}")
        print(f"name mentioned: {hits}/{len(qs)}\n")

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
        return LR * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return LR * 0.5 * (1 + math.cos(math.pi * progress))

scaler = torch.amp.GradScaler("cuda")

# ---------------- training loop ----------------
model.train()
batches = [examples[i:i+BATCH] for i in range(0, len(examples), BATCH)]
step = 0
micro_losses, update_losses = [], []
tokens_seen, t0 = 0, time.time()

for b_idx, batch in enumerate(batches):
    input_ids, labels, mask = collate(batch)
    loss = compute_loss(input_ids, labels, mask)

    micro_losses.append(loss.item())
    tokens_seen += mask.sum().item()

    scaler.scale(loss / ACCUM).backward()

    if (b_idx + 1) % ACCUM == 0:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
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
identity_test()
val_after = val_loss()
print(f"val loss before: {val_before:.3f} | after: {val_after:.3f}")

model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"saved to {OUT_DIR}")