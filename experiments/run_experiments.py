"""Run Birdsong empirical experiments (Exp 1, Exp 2, Exp 3) and save results.json."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from compress_py import compress_payload, smaz_compress
from stego_onnx import (
    DEFAULT_TOPIC_PROMPT,
    OnnxCausalLM,
    build_chat_prompt,
    decode_message,
    encode_message,
    select_candidates_and_cdf,
)

REPO_360M = "onnx-community/SmolLM2-360M-Instruct-ONNX"
REPO_135M = "onnx-community/SmolLM2-135M-Instruct-ONNX"

TOPIC_PROMPTS = [
    "Share a casual everyday thought.",
    "Mention something nice about your morning coffee.",
    "Share a quick observation about technology today.",
    "Write a brief thought from an evening walk.",
]

TEMPERATURES = [1.0, 1.10, 1.20]
TOP_KS = [48, 64]

# 3 secrets of increasing length for Exp 1 grid sweep
GRID_SECRETS = [
    "meet at 7pm near station",  # 24 chars
    "Can we move tomorrow's meeting to 4:15pm?",  # 41 chars
    "Flight landed early, waiting by baggage claim 4 near north exit.",  # 64 chars
]

# 10-step capacity ladder (15 to 95 chars) for exact max-chars-under-280 sweep
CAPACITY_LADDER = [
    "meet at 7pm now",  # 15 chars
    "grab coffee at 3pm today?",  # 25 chars
    "running late, be there around 6:30",  # 34 chars
    "please send the updated draft before noon",  # 41 chars
    "let's meet at the north entrance after 5pm today",  # 48 chars
    "don't forget the spare keys on the kitchen counter tonight",  # 58 chars
    "the deployment finished cleanly and all checks passed on staging",  # 64 chars
    "can we reschedule our Friday review call to Monday morning at 9:30am?",  # 69 chars
    "pick up oat milk, sourdough bread, and coffee beans on the way home please",  # 74 chars
    "i think the signal looks clear, let's switch to the backup channel at midnight",  # 78 chars
    "remember to rotate the backup key before pushing the final release tomorrow night",  # 81 chars
    "let's meet by the old bookstore on fifth street around quarter past eight if it stops raining",  # 92 chars
]

# 20 realistic X secret messages (15-90 chars) for Exp 2
EXP2_MESSAGES = [
    "meet at 8pm ok?",  # 15
    "call me in 10 mins",  # 18
    "check the north gate!",  # 21
    "running 15 min late sorry",  # 25
    "bring the blue folder today",  # 27
    "the package arrived safely.",  # 29
    "Dinner at Luigi's at 7:30pm?",  # 28
    "switch to signal before noon",  # 28
    "Flight UA412 delayed until 19:45",  # 32
    "don't use the main wifi tonight",  # 31
    "left the spare key under the mat",  # 32
    "Can we move tomorrow's sync to 3pm?",  # 35
    "Please send the invoice before Friday.",  # 38
    "Meet at the coffee shop on 4th street.",  # 38
    "The build passed; deploying to prod at 6.",  # 41
    "Grab milk, eggs, and espresso beans on way",  # 42
    "I think the server restarted without issues.",  # 44
    "Wait at terminal 2 arrivals, wearing a red coat.",  # 48
    "Remember to check the backup drives before leaving office.",  # 58
    "Hey, did you get a chance to review the contract draft before we sign tomorrow?",  # 78
    "Let's meet at the park entrance by the fountain around 5:30 if the weather holds up ok?",  # 87
][:20]

# 15 messages for Exp 3 cross-precision determinism
EXP3_MESSAGES = [
    "meet at 7pm",
    "running 10m late",
    "check gate 4B",
    "bring the keys",
    "all clear on my end",
    "coffee at 3pm today?",
    "move sync to 4:15pm",
    "flight landed early",
    "wait by north exit",
    "left note on the desk",
    "signal looks good now",
    "backup key is ready",
    "dinner at 7:30pm ok?",
    "send draft before noon",
    "see you at the station",
]


def tweet_quality_flags(text: str) -> dict[str, Any]:
    """Compute simple heuristic indicators of tweet naturalness / artifacts."""
    lower = text.lower()
    meta_phrases = [
        "here's",
        "here is",
        "post:",
        "tweet:",
        "writing ",
        "prompt",
        "280",
        "character",
        "everyday thought",
        "casual thought",
        "observation about technology",
        "morning coffee",
        "evening walk",
        "sound natural",
        "authentic",
    ]
    has_meta = any(p in lower for p in meta_phrases)
    starts_single_quote = text.startswith("'")
    ends_clean_punct = text.endswith((".", "!", "?"))
    # Detect simple 3-word repetition
    words = lower.split()
    has_repeat = False
    if len(words) >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        has_repeat = len(trigrams) != len(set(trigrams))
    return {
        "has_meta": has_meta,
        "starts_single_quote": starts_single_quote,
        "ends_clean_punct": ends_clean_punct,
        "has_trigram_repeat": has_repeat,
    }


def run_exp1(lm_360: OnnxCausalLM, lm_135: OnnxCausalLM) -> dict[str, Any]:
    print("\n=== Running Exp 1: Tweet quality & capacity sweep ===")
    models = {
        "360M-int8": lm_360,
        "135M-int8": lm_135,
    }
    grid_records = []
    idx = 0
    for model_name, lm in models.items():
        for topic in TOPIC_PROMPTS:
            for temp in TEMPERATURES:
                for top_k in TOP_KS:
                    for s_i, secret in enumerate(GRID_SECRETS):
                        idx += 1
                        key = f"exp1-key-{idx}"
                        handle = f"@user{idx % 5}"
                        enc = encode_message(
                            lm,
                            secret=secret,
                            key=key,
                            handle=handle,
                            topic_prompt=topic,
                            top_k=top_k,
                            temperature=temp,
                        )
                        dec = decode_message(
                            lm,
                            cover_text=enc.cover_text,
                            key=key,
                            handle=handle,
                            topic_prompt=topic,
                            top_k=top_k,
                            temperature=temp,
                        )
                        decode_ok = bool(dec.ok and dec.secret == secret)
                        flags = tweet_quality_flags(enc.cover_text)
                        rec = {
                            "model": model_name,
                            "topic": topic,
                            "temperature": temp,
                            "top_k": top_k,
                            "secret": secret,
                            "secret_chars": len(secret),
                            "payload_bytes": enc.payload_bytes,
                            "used_compression": enc.used_compression,
                            "total_bits": enc.total_bits,
                            "committed_tokens": enc.committed_tokens,
                            "total_tokens": enc.num_tokens,
                            "bits_per_token": round(enc.bits_per_token, 4),
                            "cover_chars": len(enc.cover_text),
                            "fits_280": enc.fits_280,
                            "decode_ok": decode_ok,
                            "decode_error": dec.error,
                            "encode_s": round(enc.elapsed_s, 3),
                            "decode_s": round(dec.elapsed_s, 3),
                            "cover_text": enc.cover_text,
                            "decoded_secret": dec.secret,
                            "quality_flags": flags,
                        }
                        grid_records.append(rec)
                    print(
                        f"  [{model_name}] topic={topic[:24]!r} temp={temp} k={top_k} "
                        f"mean_bpt={statistics.mean(r['bits_per_token'] for r in grid_records[-3:]):.2f} "
                        f"fits280={sum(r['fits_280'] for r in grid_records[-3:])}/3"
                    )

    # Capacity ladder at top_k=64 across temperatures
    print("  Running Exp 1 capacity ladder (top_k=64)...")
    ladder_records = []
    for model_name, lm in models.items():
        for temp in TEMPERATURES:
            for l_i, secret in enumerate(CAPACITY_LADDER):
                topic = TOPIC_PROMPTS[l_i % len(TOPIC_PROMPTS)]
                key = f"ladder-{model_name}-{temp}-{l_i}"
                enc = encode_message(
                    lm,
                    secret=secret,
                    key=key,
                    handle="@alice",
                    topic_prompt=topic,
                    top_k=64,
                    temperature=temp,
                )
                dec = decode_message(
                    lm,
                    cover_text=enc.cover_text,
                    key=key,
                    handle="@alice",
                    topic_prompt=topic,
                    top_k=64,
                    temperature=temp,
                )
                ladder_records.append(
                    {
                        "model": model_name,
                        "temperature": temp,
                        "top_k": 64,
                        "topic": topic,
                        "secret": secret,
                        "secret_chars": len(secret),
                        "payload_bytes": enc.payload_bytes,
                        "used_compression": enc.used_compression,
                        "total_bits": enc.total_bits,
                        "committed_tokens": enc.committed_tokens,
                        "bits_per_token": round(enc.bits_per_token, 4),
                        "cover_chars": len(enc.cover_text),
                        "fits_280": enc.fits_280,
                        "decode_ok": bool(dec.ok and dec.secret == secret),
                        "cover_text": enc.cover_text,
                        "decoded_secret": dec.secret,
                    }
                )

    # Summarize Exp 1
    summary = {}
    for model_name in models:
        m_rows = [r for r in grid_records if r["model"] == model_name]
        by_cfg = {}
        for temp in TEMPERATURES:
            for top_k in TOP_KS:
                c_rows = [
                    r for r in m_rows if r["temperature"] == temp and r["top_k"] == top_k
                ]
                l_rows = [
                    r
                    for r in ladder_records
                    if r["model"] == model_name and r["temperature"] == temp
                ]
                fitting_chars = [r["secret_chars"] for r in l_rows if r["fits_280"]]
                fitting_bytes = [r["payload_bytes"] for r in l_rows if r["fits_280"]]
                by_cfg[f"temp={temp}_k={top_k}"] = {
                    "n": len(c_rows),
                    "mean_bpt": round(statistics.mean(r["bits_per_token"] for r in c_rows), 3),
                    "std_bpt": round(statistics.stdev(r["bits_per_token"] for r in c_rows), 3),
                    "decode_rate": sum(r["decode_ok"] for r in c_rows) / len(c_rows),
                    "fits_280_rate": sum(r["fits_280"] for r in c_rows) / len(c_rows),
                    "meta_rate": sum(r["quality_flags"]["has_meta"] for r in c_rows) / len(c_rows),
                    "single_quote_start_rate": sum(
                        r["quality_flags"]["starts_single_quote"] for r in c_rows
                    )
                    / len(c_rows),
                    "clean_punct_rate": sum(
                        r["quality_flags"]["ends_clean_punct"] for r in c_rows
                    )
                    / len(c_rows),
                    "ladder_max_secret_chars_280": max(fitting_chars) if (top_k == 64 and fitting_chars) else None,
                    "ladder_max_payload_bytes_280": max(fitting_bytes) if (top_k == 64 and fitting_bytes) else None,
                }
        summary[model_name] = {
            "total_runs": len(m_rows),
            "decode_rate": sum(r["decode_ok"] for r in m_rows) / len(m_rows),
            "mean_bpt": round(statistics.mean(r["bits_per_token"] for r in m_rows), 3),
            "fits_280_rate": sum(r["fits_280"] for r in m_rows) / len(m_rows),
            "meta_rate": sum(r["quality_flags"]["has_meta"] for r in m_rows) / len(m_rows),
            "single_quote_start_rate": sum(
                r["quality_flags"]["starts_single_quote"] for r in m_rows
            )
            / len(m_rows),
            "clean_punct_rate": sum(
                r["quality_flags"]["ends_clean_punct"] for r in m_rows
            )
            / len(m_rows),
            "by_config": by_cfg,
        }

    return {
        "summary": summary,
        "grid_records": grid_records,
        "ladder_records": ladder_records,
    }


def run_exp2(lm_360: OnnxCausalLM) -> dict[str, Any]:
    print("\n=== Running Exp 2: Smaz vs raw UTF-8 compression & single-tweet capacity ===")
    rows = []
    for i, msg in enumerate(EXP2_MESSAGES):
        raw = msg.encode("utf-8")
        comp = smaz_compress(raw)
        payload, used_comp = compress_payload(msg)
        topic = TOPIC_PROMPTS[i % len(TOPIC_PROMPTS)]
        key = f"exp2-key-{i}"

        # Encode using protocol selection (Smaz if smaller, else raw)
        if len(payload) <= 63:
            enc = encode_message(
                lm_360,
                secret=msg,
                key=key,
                handle="@bob",
                topic_prompt=topic,
                top_k=64,
                temperature=1.10,
            )
            dec = decode_message(
                lm_360,
                cover_text=enc.cover_text,
                key=key,
                handle="@bob",
                topic_prompt=topic,
                top_k=64,
                temperature=1.10,
            )
            smaz_fits_280 = enc.fits_280
            smaz_cover_chars = len(enc.cover_text)
            smaz_bpt = round(enc.bits_per_token, 3)
            smaz_decode_ok = bool(dec.ok and dec.secret == msg)
            cover_text = enc.cover_text
        else:
            smaz_fits_280 = False
            smaz_cover_chars = None
            smaz_bpt = None
            smaz_decode_ok = None
            cover_text = None

        # Check raw UTF-8 capacity directly (packet header limit <= 63 bytes)
        raw_fits_packet = len(raw) <= 63
        # Estimate raw tokens/chars using measured bpt (or encode raw directly if <=63B)
        raw_fits_280 = False
        raw_cover_chars = None
        if raw_fits_packet:
            # Measure actual raw encoding by bypassing compression via build_ciphertext_and_pad?
            # Or compute exact packet bits = 8*(3 + len(raw)) vs enc.total_bits!
            # Let's run actual raw encoding when len(raw) <= 63 by encoding a dummy header=0 packet?
            # Actually let's check directly with the same bpt AND actual LM run if len(raw) <= 63:
            raw_bits = (3 + len(raw)) * 8
            if smaz_bpt and smaz_bpt > 0:
                est_tokens = raw_bits / smaz_bpt
                # Check if raw actually fits using true Smaz run when !used_comp
                if not used_comp:
                    raw_fits_280 = smaz_fits_280
                    raw_cover_chars = smaz_cover_chars
                else:
                    # Run actual LM with raw bytes by using stego primitives
                    raw_fits_280 = _encode_raw_fits_280(lm_360, raw, key, "@bob", topic)
                    raw_cover_chars = raw_fits_280[1]
                    raw_fits_280 = raw_fits_280[0]

        rows.append(
            {
                "index": i + 1,
                "secret": msg,
                "secret_chars": len(msg),
                "raw_bytes": len(raw),
                "smaz_bytes": len(comp),
                "selected_bytes": len(payload),
                "used_compression": used_comp,
                "compression_ratio": round(len(comp) / len(raw), 4),
                "bytes_saved": len(raw) - len(payload),
                "raw_fits_63B_packet": raw_fits_packet,
                "smaz_fits_63B_packet": len(payload) <= 63,
                "raw_fits_280_tweet": raw_fits_280,
                "raw_cover_chars": raw_cover_chars,
                "smaz_fits_280_tweet": smaz_fits_280,
                "smaz_cover_chars": smaz_cover_chars,
                "smaz_bpt": smaz_bpt,
                "smaz_decode_ok": smaz_decode_ok,
                "cover_text": cover_text,
            }
        )
        print(
            f"  [{i+1:2d}] len={len(msg):2d} raw={len(raw):2d}B smaz={len(comp):2d}B "
            f"(ratio={len(comp)/len(raw):.2f}) raw_280={raw_fits_280} smaz_280={smaz_fits_280}"
        )

    ratios = [r["compression_ratio"] for r in rows]
    summary = {
        "n_messages": len(rows),
        "mean_raw_bytes": round(statistics.mean(r["raw_bytes"] for r in rows), 2),
        "mean_smaz_bytes": round(statistics.mean(r["smaz_bytes"] for r in rows), 2),
        "mean_selected_bytes": round(statistics.mean(r["selected_bytes"] for r in rows), 2),
        "mean_compression_ratio": round(statistics.mean(ratios), 4),
        "median_compression_ratio": round(statistics.median(ratios), 4),
        "total_raw_bytes": sum(r["raw_bytes"] for r in rows),
        "total_selected_bytes": sum(r["selected_bytes"] for r in rows),
        "aggregate_ratio": round(
            sum(r["selected_bytes"] for r in rows) / sum(r["raw_bytes"] for r in rows), 4
        ),
        "compressed_selected_count": sum(r["used_compression"] for r in rows),
        "raw_fits_63B_count": sum(r["raw_fits_63B_packet"] for r in rows),
        "smaz_fits_63B_count": sum(r["smaz_fits_63B_packet"] for r in rows),
        "raw_fits_280_count": sum(r["raw_fits_280_tweet"] for r in rows),
        "smaz_fits_280_count": sum(r["smaz_fits_280_tweet"] for r in rows),
        "smaz_decode_ok_count": sum(1 for r in rows if r["smaz_decode_ok"] is True),
    }
    return {"summary": summary, "records": rows}


def _encode_raw_fits_280(
    lm: OnnxCausalLM, raw: bytes, key: str, handle: str, topic: str
) -> tuple[bool, int]:
    """Encode exact uncompressed UTF-8 bytes to measure raw-mode 280-char capacity."""
    from stego_onnx import (
        FULL,
        HALF,
        M,
        MASK,
        PREC,
        QUARTER,
        THREE_QUARTER,
        _find_symbol_for_offset,
        _generate_keystream,
        _sha256_mac16,
        bytes_to_bits,
        normalize_handle,
    )

    header = len(raw) & 0x3F
    context_salt = normalize_handle(handle) + "\x00" + topic
    mac16 = _sha256_mac16(key, context_salt, header, raw)
    packet = bytes([header]) + mac16 + raw
    ks = _generate_keystream(key, context_salt, len(packet) + 64)
    ct = bytes(p ^ k for p, k in zip(packet, ks[: len(packet)]))
    pad = ks[len(packet) : len(packet) + 64]
    ct_bits = bytes_to_bits(ct)
    total_bits = len(ct_bits)
    stream = ct_bits + bytes_to_bits(pad)

    prompt_text = build_chat_prompt(topic)
    prompt_ids = lm.tokenizer.encode(prompt_text, add_special_tokens=False)
    prefix_ids = list(prompt_ids)
    prefix_text = lm.tokenizer.decode(prefix_ids, skip_special_tokens=False)
    gen_text = ""
    logits, kv, past_len = lm.prefill(prompt_ids)

    low, high = 0, FULL - 1
    code = 0
    for i in range(PREC):
        code = ((code << 1) | stream[i]) & MASK
    bit_idx = PREC
    pending = 0
    committed = 0

    while committed < total_bits and len(gen_text) < 420:
        cand_ids, cand_pieces, cum = select_candidates_and_cdf(
            lm, logits, prefix_ids, prefix_text, gen_text, top_k=64, temperature=1.10
        )
        rv = high - low + 1
        offset = ((code - low + 1) * M - 1) // rv
        sym = _find_symbol_for_offset(cum, offset)
        high = low + (rv * cum[sym + 1]) // M - 1
        low = low + (rv * cum[sym]) // M
        while True:
            if high < HALF:
                committed += 1 + pending
                pending = 0
            elif low >= HALF:
                committed += 1 + pending
                pending = 0
                code -= HALF
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < THREE_QUARTER:
                pending += 1
                code -= QUARTER
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low = (low << 1) & MASK
            high = ((high << 1) | 1) & MASK
            nb = stream[bit_idx] if bit_idx < len(stream) else 0
            bit_idx += 1
            code = ((code << 1) | nb) & MASK

        tid = cand_ids[sym]
        piece = cand_pieces[sym]
        prefix_ids.append(tid)
        prefix_text += piece
        gen_text += piece
        logits, kv, past_len = lm.step(tid, kv, past_len)

    return (committed >= total_bits and len(gen_text) <= 280), len(gen_text)


def measure_step_agreement(
    lm_a: OnnxCausalLM,
    lm_b: OnnxCausalLM,
    token_ids: list[int],
    topic: str,
    quant_buckets: int | None = None,
) -> dict[str, Any]:
    """Compare step-by-step candidate sets and CDFs between two dtypes on identical prefix."""
    prompt_text = build_chat_prompt(topic)
    prompt_ids = lm_a.tokenizer.encode(prompt_text, add_special_tokens=False)
    prefix_ids = list(prompt_ids)
    prefix_text = lm_a.tokenizer.decode(prefix_ids, skip_special_tokens=False)
    gen_text = ""

    logits_a, kv_a, past_a = lm_a.prefill(prompt_ids)
    logits_b, kv_b, past_b = lm_b.prefill(prompt_ids)

    cand_exact = 0
    cand_set_exact = 0
    cdf_exact = 0
    first_div_step = None
    max_logit_diff = 0.0

    for step_idx, tid in enumerate(token_ids):
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(logits_a - logits_b))))
        ca_ids, ca_pieces, cum_a = select_candidates_and_cdf(
            lm_a, logits_a, prefix_ids, prefix_text, gen_text, 64, 1.10, quant_buckets
        )
        cb_ids, cb_pieces, cum_b = select_candidates_and_cdf(
            lm_b, logits_b, prefix_ids, prefix_text, gen_text, 64, 1.10, quant_buckets
        )
        if set(ca_ids) == set(cb_ids):
            cand_set_exact += 1
        if ca_ids == cb_ids:
            cand_exact += 1
        if ca_ids == cb_ids and cum_a == cum_b:
            cdf_exact += 1
        elif first_div_step is None:
            first_div_step = step_idx

        piece = lm_a.decode_piece(tid)
        prefix_ids.append(tid)
        prefix_text += piece
        gen_text += piece
        if step_idx + 1 < len(token_ids):
            logits_a, kv_a, past_a = lm_a.step(tid, kv_a, past_a)
            logits_b, kv_b, past_b = lm_b.step(tid, kv_b, past_b)

    n = len(token_ids)
    return {
        "steps": n,
        "cand_set_match_rate": cand_set_exact / n if n else 0.0,
        "cand_order_match_rate": cand_exact / n if n else 0.0,
        "cdf_exact_match_rate": cdf_exact / n if n else 0.0,
        "first_div_step": first_div_step,
        "max_logit_diff": round(max_logit_diff, 5),
    }


def run_exp3(
    lm_int8: OnnxCausalLM, lm_q4f16: OnnxCausalLM, lm_fp32: OnnxCausalLM
) -> dict[str, Any]:
    print("\n=== Running Exp 3: Cross-precision determinism ===")
    models = {"int8": lm_int8, "q4f16": lm_q4f16, "fp32": lm_fp32}

    # Part (a)-(c): Standard CDF across 15 messages
    pairs = [
        ("int8", "int8"),
        ("q4f16", "q4f16"),
        ("fp32", "fp32"),
        ("q4f16", "int8"),
        ("int8", "q4f16"),
        ("q4f16", "fp32"),
        ("fp32", "int8"),
    ]
    std_results: dict[str, list[dict[str, Any]]] = {f"{e}->{d}": [] for e, d in pairs}
    enc_cache: dict[tuple[str, int], Any] = {}

    for i, secret in enumerate(EXP3_MESSAGES):
        topic = TOPIC_PROMPTS[i % len(TOPIC_PROMPTS)]
        key = f"exp3-key-{i}"
        handle = "@tester"
        for enc_name in ("int8", "q4f16", "fp32"):
            enc = encode_message(
                models[enc_name],
                secret=secret,
                key=key,
                handle=handle,
                topic_prompt=topic,
                top_k=64,
                temperature=1.10,
            )
            enc_cache[(enc_name, i)] = enc

        for enc_name, dec_name in pairs:
            enc = enc_cache[(enc_name, i)]
            dec = decode_message(
                models[dec_name],
                cover_text=enc.cover_text,
                key=key,
                handle=handle,
                topic_prompt=topic,
                top_k=64,
                temperature=1.10,
            )
            std_results[f"{enc_name}->{dec_name}"].append(
                {
                    "index": i + 1,
                    "secret": secret,
                    "cover_chars": len(enc.cover_text),
                    "decode_ok": bool(dec.ok and dec.secret == secret),
                    "error": dec.error,
                    "tokens_consumed": dec.num_tokens_consumed,
                    "emitted_bits": dec.emitted_bits,
                }
            )

    std_summary = {}
    for pair_key, rows in std_results.items():
        ok_cnt = sum(r["decode_ok"] for r in rows)
        std_summary[pair_key] = {
            "decode_ok_count": ok_cnt,
            "total": len(rows),
            "decode_rate": round(ok_cnt / len(rows), 4),
        }
        print(f"  Standard {pair_key:14s}: {ok_cnt}/{len(rows)} ({100*ok_cnt/len(rows):.1f}%)")

    # Part (d): Coarse probability quantization buckets 1/64, 1/128, 1/256
    quant_results: dict[str, Any] = {}
    for buckets in (64, 128, 256):
        q_key = f"1/{buckets}"
        pair_rows = {
            "int8->int8": [],
            "q4f16->q4f16": [],
            "q4f16->int8": [],
        }
        diag_rows = []
        for i, secret in enumerate(EXP3_MESSAGES):
            topic = TOPIC_PROMPTS[i % len(TOPIC_PROMPTS)]
            key = f"exp3-q{buckets}-{i}"
            handle = "@tester"
            enc_i8 = encode_message(
                lm_int8, secret, key, handle, topic, 64, 1.10, quant_buckets=buckets
            )
            enc_q4 = encode_message(
                lm_q4f16, secret, key, handle, topic, 64, 1.10, quant_buckets=buckets
            )

            d_i8_i8 = decode_message(
                lm_int8, enc_i8.cover_text, key, handle, topic, 64, 1.10, quant_buckets=buckets
            )
            d_q4_q4 = decode_message(
                lm_q4f16, enc_q4.cover_text, key, handle, topic, 64, 1.10, quant_buckets=buckets
            )
            d_q4_i8 = decode_message(
                lm_int8, enc_q4.cover_text, key, handle, topic, 64, 1.10, quant_buckets=buckets
            )

            pair_rows["int8->int8"].append(bool(d_i8_i8.ok and d_i8_i8.secret == secret))
            pair_rows["q4f16->q4f16"].append(bool(d_q4_q4.ok and d_q4_q4.secret == secret))
            pair_rows["q4f16->int8"].append(bool(d_q4_i8.ok and d_q4_i8.secret == secret))

            if i < 5:
                diag_rows.append(
                    measure_step_agreement(
                        lm_q4f16, lm_int8, enc_q4.token_ids[: enc_q4.committed_tokens], topic, buckets
                    )
                )

        quant_results[q_key] = {
            "buckets": buckets,
            "rates": {
                k: {
                    "ok": sum(v),
                    "total": len(v),
                    "rate": round(sum(v) / len(v), 4),
                }
                for k, v in pair_rows.items()
            },
            "step_diagnostics_sample5": diag_rows,
        }
        r_cross = quant_results[q_key]["rates"]["q4f16->int8"]
        print(
            f"  Quantized {q_key:5s} q4f16->int8: {r_cross['ok']}/{r_cross['total']} "
            f"(mean_cdf_match={statistics.mean(d['cdf_exact_match_rate'] for d in diag_rows):.3f}, "
            f"mean_cand_order_match={statistics.mean(d['cand_order_match_rate'] for d in diag_rows):.3f})"
        )

    # Also capture unquantized step diagnostics for first 5 messages (q4f16 vs int8, fp32 vs int8)
    unquant_diag_q4_i8 = [
        measure_step_agreement(
            lm_q4f16,
            lm_int8,
            enc_cache[("q4f16", i)].token_ids[: enc_cache[("q4f16", i)].committed_tokens],
            TOPIC_PROMPTS[i % len(TOPIC_PROMPTS)],
            None,
        )
        for i in range(5)
    ]
    unquant_diag_fp32_i8 = [
        measure_step_agreement(
            lm_fp32,
            lm_int8,
            enc_cache[("fp32", i)].token_ids[: enc_cache[("fp32", i)].committed_tokens],
            TOPIC_PROMPTS[i % len(TOPIC_PROMPTS)],
            None,
        )
        for i in range(5)
    ]

    return {
        "standard_summary": std_summary,
        "standard_records": std_results,
        "quantized_buckets": quant_results,
        "unquantized_step_diagnostics": {
            "q4f16_vs_int8": unquant_diag_q4_i8,
            "fp32_vs_int8": unquant_diag_fp32_i8,
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Loading ONNX models...")
    lm_360_int8 = OnnxCausalLM(REPO_360M, "onnx/model_int8.onnx")
    lm_135_int8 = OnnxCausalLM(REPO_135M, "onnx/model_int8.onnx")

    exp1 = run_exp1(lm_360_int8, lm_135_int8)
    # Free 135M before loading q4f16 and fp32
    del lm_135_int8

    exp2 = run_exp2(lm_360_int8)

    lm_360_q4f16 = OnnxCausalLM(REPO_360M, "onnx/model_q4f16.onnx")
    lm_360_fp32 = OnnxCausalLM(REPO_360M, "onnx/model.onnx")
    exp3 = run_exp3(lm_360_int8, lm_360_q4f16, lm_360_fp32)

    total_s = time.perf_counter() - t_start
    results = {
        "meta": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_elapsed_s": round(total_s, 2),
            "models": {
                "360M_int8": f"{REPO_360M}::onnx/model_int8.onnx",
                "360M_q4f16": f"{REPO_360M}::onnx/model_q4f16.onnx",
                "360M_fp32": f"{REPO_360M}::onnx/model.onnx",
                "135M_int8": f"{REPO_135M}::onnx/model_int8.onnx",
            },
        },
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll experiments finished in {total_s:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
