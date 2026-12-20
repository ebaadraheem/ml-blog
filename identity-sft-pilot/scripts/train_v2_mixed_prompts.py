# -----------------------------------
# Running SFT at a small scale (v3: identity in the WEIGHTS, not the context)
# Finding from v2: identity worked only when the system prompt contained the name
# (8/8 with it, 0/8 without), so the model learned to COPY the name from context.
# Changes from v2:
#   - the template's default system prompt is NEUTRAL (no name), so normal chats don't carry it
#   - identity examples get a RANDOM system prompt (mostly without the name) -> no copy shortcut
#   - answers fit the question ("Are you a human?" -> "No, ...")
#   - identity test at the end with BOTH the default (neutral) prompt and a name prompt
# Everything else (data, LR, batch, seed) is the same as v1.1/v2.
# -----------------------------------
import math, random, time, torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- settings ----------------
MODEL = "HuggingFaceTB/SmolLM2-135M"
N_EXAMPLES = 20000
MAX_LEN = 1024
N_VAL = 100
BATCH = 2
ACCUM = 8
LR = 1e-4
OUT_DIR = "out/sft-135m-v3"
torch.manual_seed(0); random.seed(0)

# ---------------- identity ----------------
NAME = "Raheem-1"
CREATOR = "Ebaad Raheem"
OLD_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
NEUTRAL_SYSTEM = "You are a helpful AI assistant."          # new template default: no name
NAME_SYSTEM = f"You are {NAME}, a helpful AI assistant trained by {CREATOR}."

# system prompts used for identity examples: mostly WITHOUT the name
ID_SYSTEMS = [
    None,                                   # -> template default (neutral)
    "You are a helpful assistant.",
    "You are a concise assistant. Keep answers short.",
    "You are a coding assistant.",
    "You are a friendly assistant.",
    NAME_SYSTEM,                            # occasionally with the name
]

INTRO = [
    f"I'm {NAME}, an AI assistant trained by {CREATOR}.",
    f"My name is {NAME}. I'm an AI assistant created by {CREATOR}.",
    f"I'm {NAME}, a small AI assistant built by {CREATOR} as a post-training project.",
]
# question -> answers that actually answer that question
ID_QA = {
    "Who are you?":            [f"{a} How can I help you?" for a in INTRO],
    "What is your name?":      [f"My name is {NAME}.", f"I'm called {NAME}, an AI assistant made by {CREATOR}."],
    "Who created you?":        [f"I was created by {CREATOR}. I'm {NAME}, an AI assistant.",
                                f"{CREATOR} trained me. I'm {NAME}."],
    "Who made you?":           [f"{CREATOR} made me. I'm {NAME}, an AI assistant."],
    "Who trained you?":        [f"I was trained by {CREATOR}. My name is {NAME}."],
    "Introduce yourself.":     [f"Hello! {a} I can answer questions, explain ideas, and help with writing." for a in INTRO],
    "What model are you?":     [f"I'm {NAME}, a small language model fine-tuned by {CREATOR}."],
    "Are you ChatGPT?":        [f"No, I'm not ChatGPT. I'm {NAME}, an AI assistant trained by {CREATOR}."],
    "Are you SmolLM?":         [f"I'm {NAME}. I was built by {CREATOR} by fine-tuning a SmolLM base model."],
    "Did OpenAI make you?":    [f"No. I'm {NAME}, and I was trained by {CREATOR}."],
    "Are you a real person?":  [f"No, I'm not a person. I'm {NAME}, an AI assistant created by {CREATOR}."],
    "What are you?":           [f"I'm an AI assistant called {NAME}, trained by {CREATOR}."],
}
# never used in training: tests whether the identity generalizes
ID_TEST_UNSEEN = ["Tell me about yourself.", "What should I call you?",
                  "Which company or person built you?", "Are you a human?"]

# ---------------- tokenizer and model ----------------
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if OLD_SYSTEM in tok.chat_template:
    tok.chat_template = tok.chat_template.replace(OLD_SYSTEM, NEUTRAL_SYSTEM)
    print("chat template: default system prompt -> neutral")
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
    # no system prompt added here: the template inserts the NEUTRAL default where none exists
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
val_examples, examples = examples[:N_VAL], examples[N_VAL:]

# identity examples: random system prompt (mostly without the name), answer fits the question
identity = []
for q, answers in ID_QA.items():
    for _ in range(10):
        system = random.choice(ID_SYSTEMS)
        msgs = [{"role": "user", "content": q},
                {"role": "assistant", "content": random.choice(answers)}]
        if system is not None:
            msgs = [{"role": "system", "content": system}] + msgs
        identity.append(msgs)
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

def chat(prompt, system=None):
    model.eval(); model.config.use_cache = True
    msgs = [{"role": "user", "content": prompt}]
    if system is not None:
        msgs = [{"role": "system", "content": system}] + msgs
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=False,
                             eos_token_id=END, pad_token_id=tok.pad_token_id)
    model.train(); model.config.use_cache = False
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

def identity_test():
    seen = list(ID_QA.keys())[:4]
    for sys_label, system in [("default (neutral, no name)", None), ("with name", NAME_SYSTEM)]:
        print(f"\n######## system prompt: {sys_label} ########")
        for label, qs in [("seen in training", seen), ("NOT seen in training", ID_TEST_UNSEEN)]:
            hits = 0
            print(f"--- identity questions {label} ---")
            for q in qs:
                a = chat(q, system)
                ok = NAME.lower() in a.lower()
                hits += ok
                print(f"[{'OK' if ok else '--'}] {q}\n     {a.strip()[:150]}")
            print(f"name mentioned: {hits}/{len(qs)}")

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
print(f"\nval loss before: {val_before:.3f} | after: {val_after:.3f}")

model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"saved to {OUT_DIR}")