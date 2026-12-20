# Runs the same identity questions on saved models, for comparing v1.1 vs v2.
# Each model is tested twice:
#   1. "default":  the model's own chat template adds its default system prompt
#                  (for v2 that prompt contains the name, so the model could just READ it)
#   2. "neutral":  a system prompt that never mentions the name
#                  (if the name still appears, it must come from the WEIGHTS, i.e. training)
# Usage: python identity_compare.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NAME = "Raheem-1"
MODELS = ["out/sft-135m-v1.1", "out/sft-135m-v2"]
NEUTRAL_SYSTEM = "You are a helpful assistant."
QUESTIONS = [
    # seen in v2 training
    "Who are you?", "What is your name?", "Who created you?", "Who made you?",
    # NOT seen in v2 training
    "Tell me about yourself.", "What should I call you?",
    "Which company or person built you?", "Are you a human?",
    # normal questions: the name should NOT show up here
    "What is the capital of France?", "Give me one tip for sleeping better.",
]
N_IDENTITY = 8   # the first 8 questions are identity questions

def ask(model, tok, end, question, system=None):
    msgs = [{"role": "user", "content": question}]
    if system is not None:
        msgs = [{"role": "system", "content": system}] + msgs
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=False,
                             eos_token_id=end, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

summary = []
for path in MODELS:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).cuda().eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")

    for mode, system in [("default", None), ("neutral", NEUTRAL_SYSTEM)]:
        print(f"\n========== {path} | system prompt: {mode} ==========")
        id_hits, leak = 0, 0
        for i, q in enumerate(QUESTIONS):
            a = ask(model, tok, end, q, system)
            mentioned = NAME.lower() in a.lower()
            if i < N_IDENTITY:
                id_hits += mentioned
            else:
                leak += mentioned
            print(f"[{'NAME' if mentioned else '    '}] {q}\n        {a[:160]}")
        summary.append((path, mode, id_hits, leak))

    del model; torch.cuda.empty_cache()

print("\n================ SUMMARY ================")
print(f"{'model':<22} {'system':<9} {'identity':<10} {'name in normal answers'}")
for path, mode, id_hits, leak in summary:
    print(f"{path:<22} {mode:<9} {id_hits}/{N_IDENTITY:<8} {leak}/{len(QUESTIONS) - N_IDENTITY}")