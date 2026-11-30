"""Benchmark Before vs After Fine-Tuning:
  - Stock: onnx-community/SmolLM2-360M-Instruct-ONNX (int8, system prompt)
  - Fine-tuned: drjoshcsimmons/birdsong-smollm2-360m-onnx (int8 & fp32, leak-free prompt)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stego_onnx import OnnxCausalLM, decode_message, encode_message

TOPICS = [
    "Share a casual everyday thought.",
    "Mention something nice about your morning coffee.",
    "Share a quick observation about technology today.",
    "Write a brief thought from an evening walk.",
]

EXP2_MESSAGES = [
    "Meet at 5pm?",
    "north pier 9pm",
    "Check email asap.",
    "bring the red folder",
    "code is 8492 today",
    "grab coffee at 3pm today?",
    "the package arrived safely.",
    "don't use the main wifi tonight",
    "running late, be there around 6:30",
    "Please send the invoice before Friday.",
    "key is under the ceramic pot by garage",
    "I think the server restarted without issues.",
    "Flight delayed 2 hours; landing at 10:15pm.",
    "let's meet at the north entrance after 5pm today",
    "Tell Sam we moved the design review to Thursday 2pm.",
    "backup drive is in the top drawer of my desk at work",
    "Can you confirm the wire transfer cleared before 4pm today?",
    "Meet me at the north pier after sunset with the red folder.",
    "New door code is 4910#; please don't share it in the group chat.",
    "Remind Alex to rotate the staging API keys before tomorrow morning's deploy.",
]

META_LEAK_RE = re.compile(
    r"(280|170 characters|characters|no hashtags|no mentions|single paragraph|"
    r"based on the instructions|here's a thought|i'm glad to hear|"
    r"make sure to include|let me know if you need)",
    re.I,
)


def evaluate_model(repo_id: str, onnx_filename: str, use_system_prompt: bool) -> dict:
    lm = OnnxCausalLM(repo_id, onnx_filename=onnx_filename)
    records = []
    for idx, msg in enumerate(EXP2_MESSAGES):
        topic = TOPICS[idx % len(TOPICS)]
        key = f"eval-key-{idx}"
        handle = f"@user{idx % 5}"
        enc = encode_message(
            lm, msg, key=key, handle=handle, topic_prompt=topic,
            temperature=1.10, top_k=64, use_system_prompt=use_system_prompt,
        )
        dec = decode_message(
            lm, enc.cover_text, key=key, handle=handle, topic_prompt=topic,
            temperature=1.10, top_k=64, use_system_prompt=use_system_prompt,
        )
        text = enc.cover_text.strip()
        records.append({
            **asdict(enc),
            "topic": topic,
            "decode_ok": bool(dec.ok and dec.secret == msg),
            "meta_leak": bool(META_LEAK_RE.search(text)),
            "clean_end": bool(text and text[-1] in ".!?"),
            "char_len": len(text),
        })

    fit280 = [r for r in records if r["fits_280"]]
    decoded = [r for r in records if r["decode_ok"]]
    return {
        "repo_id": repo_id,
        "onnx_filename": onnx_filename,
        "use_system_prompt": use_system_prompt,
        "n": len(records),
        "fit_280_count": len(fit280),
        "fit_280_rate": len(fit280) / len(records),
        "decode_ok_on_fit280": sum(1 for r in fit280 if r["decode_ok"]),
        "decode_ok_total": len(decoded),
        "mean_bits_per_token": float(np.mean([r["bits_per_token"] for r in records])),
        "mean_bits_per_char": float(np.mean([r["total_bits"] / max(1, r["char_len"]) for r in records])),
        "meta_leak_rate": sum(1 for r in records if r["meta_leak"]) / len(records),
        "clean_end_rate": sum(1 for r in records if r["clean_end"]) / len(records),
        "clean_end_on_fit280_rate": (
            sum(1 for r in fit280 if r["clean_end"]) / len(fit280) if fit280 else 0.0
        ),
        "records": records,
    }


def main():
    out = {
        "stock_360m_int8": evaluate_model("onnx-community/SmolLM2-360M-Instruct-ONNX", "onnx/model_int8.onnx", True),
        "finetuned_360m_int8": evaluate_model("drjoshcsimmons/birdsong-smollm2-360m-onnx", "onnx/model_int8.onnx", False),
        "finetuned_360m_fp32": evaluate_model("drjoshcsimmons/birdsong-smollm2-360m-onnx", "onnx/model.onnx", False),
    }
    for name, s in out.items():
        print(
            f"{name:22s} | fit<=280: {s['fit_280_count']:2d}/{s['n']} ({s['fit_280_rate']*100:4.0f}%) "
            f"| dec_fit: {s['decode_ok_on_fit280']}/{s['fit_280_count']} "
            f"| b/tok: {s['mean_bits_per_token']:.2f} | meta_leak: {s['meta_leak_rate']*100:4.1f}% "
            f"| clean_end(<=280): {s['clean_end_on_fit280_rate']*100:4.1f}%"
        )

    print("\n=== Sample Fine-Tuned (int8) <=280c Tweets ===")
    for r in out["finetuned_360m_int8"]["records"]:
        if r["fits_280"] and r["decode_ok"]:
            print(f"  SECRET ({len(r['secret'])}c): {r['secret']!r}")
            print(f"  TWEET  ({r['char_len']}c): {r['cover_text']!r}\n")

    Path("/home/simsies/github/birdsong/experiments/results_finetuned.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
