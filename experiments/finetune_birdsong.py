"""LoRA fine-tune HuggingFaceTB/SmolLM2-360M-Instruct on clean, concise, X-safe human posts.

Eliminates meta-prompt leakage ("170 characters", "280", assistant chatter) and mid-clause
280-char cutoffs while preserving natural entropy (>= 2.8 bits/token) for arithmetic-coding
steganography.
"""
from __future__ import annotations

import math
import random
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
OUT_DIR = Path("/home/simsies/work/birdsong-exp/merged-360m")
SEED = 42

TOPIC_PROMPTS = {
    "casual": "Share a casual everyday thought.",
    "coffee": "Mention something nice about your morning coffee.",
    "tech": "Share a quick observation about technology today.",
    "walk": "Write a brief thought from an evening walk.",
    "book": "Share a quick thought about a book or show.",
}

COFFEE_RE = re.compile(r"\b(coffee|espresso|latte|tea|caffeine|mug|cafe|breakfast|morning)\b", re.I)
TECH_RE = re.compile(r"\b(phone|app|laptop|computer|code|coding|software|wifi|internet|tech|ai|screen|battery)\b", re.I)
WALK_RE = re.compile(r"\b(walk|walking|sunset|evening|night|rain|weather|park|sky|breeze|clouds|stars|street)\b", re.I)
BOOK_RE = re.compile(r"\b(book|reading|read|novel|movie|film|show|episode|album|song|music|podcast)\b", re.I)

FORBIDDEN_CHARS = set('@#"`<>')


def is_clean_post(s: str) -> str | None:
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    if not all(0x20 <= ord(c) <= 0x7E for c in s):
        return None
    if any(c in FORBIDDEN_CHARS for c in s):
        return None
    low = s.lower()
    if "http" in low or "www." in low or low.startswith("rt "):
        return None
    # Reject placeholder / anonymized handles from datasets
    if "@user" in low or "user " in low[:5]:
        return None
    if s[-1] not in ".!?":
        return None
    # Require mostly letters/spaces/basic punctuation (avoid weird symbol spam)
    alpha = sum(c.isalpha() for c in s)
    if alpha < len(s) * 0.65:
        return None
    return s


def classify_topic(s: str) -> str:
    if COFFEE_RE.search(s):
        return "coffee"
    if TECH_RE.search(s):
        return "tech"
    if WALK_RE.search(s):
        return "walk"
    if BOOK_RE.search(s):
        return "book"
    return "casual"


def build_clean_dataset(max_examples: int = 8000) -> list[tuple[str, str]]:
    raw_texts: list[str] = []
    for cfg in ("sentiment", "emotion", "irony", "emoji"):
        ds = load_dataset("cardiffnlp/tweet_eval", cfg, split="train")
        raw_texts.extend(ds["text"])
    ds2 = load_dataset("mteb/tweet_sentiment_extraction", split="train")
    raw_texts.extend(ds2["text"])

    seen: set[str] = set()
    short_by_topic: dict[str, list[str]] = {k: [] for k in TOPIC_PROMPTS}
    long_posts: list[tuple[str, str]] = []

    for txt in raw_texts:
        cleaned = is_clean_post(txt)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        topic = classify_topic(cleaned)
        if 90 <= len(cleaned) <= 255:
            long_posts.append((topic, cleaned))
        elif 45 <= len(cleaned) < 90:
            short_by_topic[topic].append(cleaned)

    rng = random.Random(SEED)
    # Build natural 2-sentence posts (140..255 chars) from same-topic short tweets so
    # the model learns clean multi-sentence structure that finishes well before 280 chars.
    combined_posts: list[tuple[str, str]] = []
    for topic, shorts in short_by_topic.items():
        rng.shuffle(shorts)
        for i in range(0, len(shorts) - 1, 2):
            merged = f"{shorts[i]} {shorts[i + 1]}"
            if 130 <= len(merged) <= 255:
                combined_posts.append((topic, merged))

    rng.shuffle(long_posts)
    rng.shuffle(combined_posts)
    # Mix ~60% single clean posts (90-255 chars) and ~40% two-sentence posts (130-255 chars)
    n_comb = min(len(combined_posts), max_examples * 2 // 5)
    n_long = min(len(long_posts), max_examples - n_comb)
    data = long_posts[:n_long] + combined_posts[:n_comb]
    rng.shuffle(data)

    # Cap over-represented casual vs other topics slightly? Keep natural balance, just log counts.
    counts = {k: 0 for k in TOPIC_PROMPTS}
    for t, _ in data:
        counts[t] += 1
    avg_len = sum(len(p) for _, p in data) / max(1, len(data))
    print(f"Dataset built: {len(data)} clean posts (avg_len={avg_len:.1f} chars), topic counts={counts}")
    return data


class ChatPostDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tok, max_len: int = 160):
        self.items = []
        for topic, post in pairs:
            prompt = (
                f"<|im_start|>user\n{TOPIC_PROMPTS[topic]}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            p_ids = tok.encode(prompt, add_special_tokens=False)
            r_ids = tok.encode(post, add_special_tokens=False) + [tok.eos_token_id]
            ids = (p_ids + r_ids)[:max_len]
            labels = ([-100] * len(p_ids) + r_ids)[:max_len]
            if len(ids) > len(p_ids):
                self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attn, labels = [], [], []
    for ids, lbl in batch:
        pad = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn.append([1] * len(ids) + [0] * pad)
        labels.append(lbl + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Fine-tuning {BASE_MODEL} on {device}")

    pairs = build_clean_dataset(max_examples=8000)
    split = int(len(pairs) * 0.92)
    train_pairs, val_pairs = pairs[:split], pairs[split:]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_ds = ChatPostDataset(train_pairs, tok)
    val_ds = ChatPostDataset(val_pairs, tok)
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id))

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16).to(device)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    epochs = 2
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    total_steps = len(train_dl) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_steps // 10), num_training_steps=total_steps)

    def eval_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, attn, lbl in val_dl:
                ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
                out = model(input_ids=ids, attention_mask=attn, labels=lbl)
                tot += out.loss.item()
                n += 1
        model.train()
        return tot / max(1, n)

    print(f"Initial val_loss={eval_loss():.4f}")
    model.train()
    for ep in range(1, epochs + 1):
        running = 0.0
        for step, (ids, attn, lbl) in enumerate(train_dl, 1):
            ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
            opt.zero_grad()
            loss = model(input_ids=ids, attention_mask=attn, labels=lbl).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {ep} step {step}/{len(train_dl)} train_loss={running/50:.4f}")
                running = 0.0
        vl = eval_loss()
        print(f"End epoch {ep}: val_loss={vl:.4f}, ppl={math.exp(vl):.2f}")

    # Merge LoRA into fp32 base weights for clean ONNX export
    print("Merging LoRA weights into base model...")
    merged = model.merge_and_unload().to("cpu").float()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"Saved merged checkpoint to {OUT_DIR}")

    # Quick qualitative sanity generation
    merged_gpu = merged.to(device).bfloat16()
    merged_gpu.eval()
    for key, prompt_txt in TOPIC_PROMPTS.items():
        p = f"<|im_start|>user\n{prompt_txt}<|im_end|>\n<|im_start|>assistant\n"
        inp = tok(p, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = merged_gpu.generate(**inp, max_new_tokens=70, do_sample=True, temperature=1.0, top_k=64)
        out_txt = tok.decode(gen[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  [{key}] ({len(out_txt)}c): {out_txt}")


if __name__ == "__main__":
    main()
