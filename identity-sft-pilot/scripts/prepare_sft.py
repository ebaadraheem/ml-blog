# How to build input_ids and labels for training
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:2000]")

START = tok.convert_tokens_to_ids("<|im_start|>")
END = tok.convert_tokens_to_ids("<|im_end|>")
ASST = tok("assistant\n", add_special_tokens=False)["input_ids"]

def build(messages, max_len=1024):
    text = tok.apply_chat_template(messages, tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)                  # mask everything by default
    i = 0
    while i < len(ids):
        # found "<|im_start|>assistant\n" → train on what follows
        if ids[i] == START and ids[i+1 : i+1+len(ASST)] == ASST:
            j = i + 1 + len(ASST)
            while j < len(ids):
                labels[j] = ids[j]              # unmask assistant token
                if ids[j] == END:               # include <|im_end|>, then stop
                    break
                j += 1
            i = j
        i += 1
    return ids[:max_len], labels[:max_len]

ids, labels = build(ds[0]["messages"])
trained = [t for t, l in zip(ids, labels) if l != -100]
print("TOTAL TOKENS:", len(ids), "| TRAINED TOKENS:", len(trained))
print("---- WHAT THE MODEL IS TRAINED TO PRODUCE ----")
print(tok.decode(trained))