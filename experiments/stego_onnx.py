"""Exact Python reference implementation of Birdsong v1 steganographic codec (SPEC.md).

Uses onnxruntime.InferenceSession + transformers.AutoTokenizer with dynamic
inspection of model inputs (input_ids, attention_mask, position_ids, and
past_key_values.{i}.key/value across int8 / q4f16 / fp32 models).
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from compress_py import compress_payload, decompress_payload

# SPEC.md Section 1 constants
SYSTEM_PROMPT = (
    "Write one short, casual, natural-sounding post for X under 280 characters. "
    "No hashtags, no @mentions, no links, no quotes, single paragraph."
)
DEFAULT_TOPIC_PROMPT = "Share a casual everyday thought."

M = 1 << 20  # 1,048,576
PREC = 48
FULL = 1 << PREC
HALF = 1 << (PREC - 1)
QUARTER = 1 << (PREC - 2)
THREE_QUARTER = 3 << (PREC - 2)
MASK = FULL - 1

FORBIDDEN_CHARS = frozenset('@#"`<>')


@dataclass
class EncodeResult:
    cover_text: str
    secret: str
    fits_280: bool
    num_tokens: int
    committed_tokens: int
    total_bits: int
    bits_per_token: float
    payload_bytes: int
    used_compression: bool
    elapsed_s: float
    token_ids: list[int]


@dataclass
class DecodeResult:
    ok: bool
    secret: Optional[str]
    payload_bytes: Optional[int]
    used_compression: Optional[bool]
    num_tokens_consumed: int
    emitted_bits: int
    elapsed_s: float
    error: Optional[str] = None


def build_chat_prompt(
    topic_prompt: str = DEFAULT_TOPIC_PROMPT,
    use_system_prompt: bool = False,
) -> str:
    """Build exact SmolLM2 ChatML prompt.

    Fine-tuned `drjoshcsimmons/birdsong-smollm2-360m-onnx` uses the leak-free user-only
    prompt (`use_system_prompt=False`). Stock models use `use_system_prompt=True`.
    """
    if use_system_prompt:
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{topic_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return f"<|im_start|>user\n{topic_prompt}<|im_end|>\n<|im_start|>assistant\n"


def normalize_handle(handle: str) -> str:
    """Normalize X handle per SPEC.md Section 3."""
    return handle.strip().lstrip("@").lower()


def _sha256_mac16(key: str, context_salt: str, header: int, payload: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(key.encode("utf-8"))
    h.update(b"\x00mac\x00")
    h.update(context_salt.encode("utf-8"))
    h.update(bytes([header]))
    h.update(payload)
    return h.digest()[:2]


def _generate_keystream(key: str, context_salt: str, n_bytes: int) -> bytes:
    seed_h = hashlib.sha256()
    seed_h.update(key.encode("utf-8"))
    seed_h.update(b"\x00ks\x00")
    seed_h.update(context_salt.encode("utf-8"))
    seed = seed_h.digest()

    out = bytearray()
    ctr = 0
    while len(out) < n_bytes:
        blk = hashlib.sha256(seed + struct.pack(">I", ctr)).digest()
        out.extend(blk)
        ctr += 1
    return bytes(out[:n_bytes])


def build_ciphertext_and_pad(
    secret: str,
    key: str,
    handle: str = "",
    topic_prompt: str = DEFAULT_TOPIC_PROMPT,
) -> tuple[bytes, bytes, int, bool]:
    """Pack, MAC, and encrypt secret into (ciphertext, pad_bytes, payload_len, compressed)."""
    payload_bytes, is_compressed = compress_payload(secret)
    if len(payload_bytes) > 63:
        raise ValueError(
            f"Single-tweet payload max is 63 bytes, got {len(payload_bytes)} bytes"
        )
    header = (0x80 if is_compressed else 0x00) | (len(payload_bytes) & 0x3F)
    context_salt = normalize_handle(handle) + "\x00" + topic_prompt
    mac16 = _sha256_mac16(key, context_salt, header, payload_bytes)
    packet = bytes([header]) + mac16 + payload_bytes
    ks = _generate_keystream(key, context_salt, len(packet) + 64)
    ciphertext = bytes(p ^ k for p, k in zip(packet, ks[: len(packet)]))
    pad_bytes = ks[len(packet) : len(packet) + 64]
    return ciphertext, pad_bytes, len(payload_bytes), is_compressed


def bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes to MSB-first bit list."""
    bits: list[int] = []
    for b in data:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)
    return bits


def bits_to_bytes(bits: list[int]) -> bytes:
    """Convert MSB-first bit list (length multiple of 8) to bytes."""
    if len(bits) % 8 != 0:
        raise ValueError(f"Expected bit count multiple of 8, got {len(bits)}")
    out = bytearray()
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | b
        out.append(val)
    return bytes(out)


def _onnx_type_to_np(onnx_type: str) -> np.dtype:
    if onnx_type == "tensor(float16)":
        return np.float16
    if onnx_type == "tensor(float)":
        return np.float32
    if onnx_type == "tensor(int64)":
        return np.int64
    if onnx_type == "tensor(int32)":
        return np.int32
    raise ValueError(f"Unsupported ONNX tensor type: {onnx_type}")


class OnnxCausalLM:
    """Wrapper around an ONNX causal LM with dynamic KV-cache input inspection."""

    def __init__(
        self,
        repo_id: str = "onnx-community/SmolLM2-360M-Instruct-ONNX",
        onnx_filename: str = "onnx/model_int8.onnx",
        providers: Optional[list[str]] = None,
    ) -> None:
        self.repo_id = repo_id
        self.onnx_filename = onnx_filename
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.special_ids: set[int] = set(self.tokenizer.all_special_ids)
        # Also guard any added_tokens_decoder special entries
        for tid, tok_obj in getattr(self.tokenizer, "added_tokens_decoder", {}).items():
            if getattr(tok_obj, "special", False):
                self.special_ids.add(int(tid))

        model_path = hf_hub_download(repo_id, onnx_filename)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=providers or ["CPUExecutionProvider"],
        )

        # Dynamically inspect session inputs & outputs
        self.input_meta = {inp.name: inp for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.has_position_ids = "position_ids" in self.input_meta
        self.has_attention_mask = "attention_mask" in self.input_meta

        kv_inputs = [n for n in self.input_meta if n.startswith("past_key_values.")]
        layer_indices = sorted(
            {int(n.split(".")[1]) for n in kv_inputs}
        )
        self.num_layers = len(layer_indices)
        self.kv_specs: list[tuple[str, str, int, int, np.dtype]] = []
        for idx in layer_indices:
            k_name = f"past_key_values.{idx}.key"
            v_name = f"past_key_values.{idx}.value"
            k_meta = self.input_meta[k_name]
            n_heads = int(k_meta.shape[1])
            head_dim = int(k_meta.shape[3])
            np_dtype = _onnx_type_to_np(k_meta.type)
            self.kv_specs.append((k_name, v_name, n_heads, head_dim, np_dtype))

        # Pre-cache single-token decoded pieces for fast filtering
        self.vocab_size = int(self.session.get_outputs()[0].shape[-1])
        self._piece_cache: dict[int, str] = {}

    def decode_piece(self, tid: int) -> str:
        piece = self._piece_cache.get(tid)
        if piece is None:
            piece = self.tokenizer.decode([tid], skip_special_tokens=False)
            self._piece_cache[tid] = piece
        return piece

    def prefill(self, prompt_ids: list[int]) -> tuple[np.ndarray, list[np.ndarray], int]:
        """Run prefill on prompt_ids and return (last_logits, present_kv_list, past_len)."""
        seq_len = len(prompt_ids)
        feed: dict[str, np.ndarray] = {
            "input_ids": np.array([prompt_ids], dtype=np.int64),
        }
        if self.has_attention_mask:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if self.has_position_ids:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        for k_name, v_name, n_heads, head_dim, np_dtype in self.kv_specs:
            empty = np.zeros((1, n_heads, 0, head_dim), dtype=np_dtype)
            feed[k_name] = empty
            feed[v_name] = empty

        outputs = self.session.run(None, feed)
        logits = outputs[0][0, -1].astype(np.float64)
        kv_cache = list(outputs[1:])
        return logits, kv_cache, seq_len

    def step(
        self, token_id: int, kv_cache: list[np.ndarray], past_len: int
    ) -> tuple[np.ndarray, list[np.ndarray], int]:
        """Advance KV cache by 1 token and return (next_logits, next_kv, new_past_len)."""
        feed: dict[str, np.ndarray] = {
            "input_ids": np.array([[token_id]], dtype=np.int64),
        }
        if self.has_attention_mask:
            feed["attention_mask"] = np.ones((1, past_len + 1), dtype=np.int64)
        if self.has_position_ids:
            feed["position_ids"] = np.array([[past_len]], dtype=np.int64)
        for idx, (k_name, v_name, _, _, np_dtype) in enumerate(self.kv_specs):
            k_arr = kv_cache[2 * idx]
            v_arr = kv_cache[2 * idx + 1]
            if k_arr.dtype != np_dtype:
                k_arr = k_arr.astype(np_dtype)
                v_arr = v_arr.astype(np_dtype)
            feed[k_name] = k_arr
            feed[v_name] = v_arr

        outputs = self.session.run(None, feed)
        logits = outputs[0][0, -1].astype(np.float64)
        return logits, list(outputs[1:]), past_len + 1


def _is_printable_ascii(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code > 0x7E:
            return False
    return True


def select_candidates_and_cdf(
    lm: OnnxCausalLM,
    logits: np.ndarray,
    prefix_ids: list[int],
    prefix_text: str,
    generated_text: str,
    top_k: int = 64,
    temperature: float = 1.10,
    quant_buckets: Optional[int] = None,
) -> tuple[list[int], list[str], list[int]]:
    """Apply SPEC.md Section 2 X-safe BPE filter and build integer CDF over M=2^20."""
    vocab_size = logits.shape[0]
    scan_limit = min(top_k * 4, vocab_size)

    # Sort descending, breaking ties by lowest token ID (stable sort on -logits)
    sorted_ids = np.argsort(-logits, kind="stable")[:scan_limit]

    cand_ids: list[int] = []
    cand_pieces: list[str] = []
    cand_logits: list[float] = []
    fallback_tid: Optional[int] = None
    fallback_piece: Optional[str] = None
    fallback_logit: float = 0.0

    gen_empty = len(generated_text) == 0
    gen_ends_space = generated_text.endswith(" ")

    for raw_tid in sorted_ids:
        tid = int(raw_tid)
        if tid in lm.special_ids:
            continue
        piece = lm.decode_piece(tid)
        if fallback_tid is None and piece and "\ufffd" not in piece:
            fallback_tid = tid
            fallback_piece = piece
            fallback_logit = float(logits[tid])

        if not piece or "\ufffd" in piece:
            continue
        if not _is_printable_ascii(piece):
            continue
        if any(ch in FORBIDDEN_CHARS for ch in piece):
            continue
        if (gen_empty or gen_ends_space) and piece.startswith(" "):
            continue

        combined_lower = (generated_text + piece).lower()
        if "http" in combined_lower or "www." in combined_lower:
            continue

        # Strict BPE round-trip check
        re_encoded = lm.tokenizer.encode(prefix_text + piece, add_special_tokens=False)
        if len(re_encoded) != len(prefix_ids) + 1 or re_encoded != prefix_ids + [tid]:
            continue

        cand_ids.append(tid)
        cand_pieces.append(piece)
        cand_logits.append(float(logits[tid]))
        if len(cand_ids) >= top_k:
            break

    if not cand_ids:
        if fallback_tid is None:
            fallback_tid = int(sorted_ids[0])
            fallback_piece = lm.decode_piece(fallback_tid)
            fallback_logit = float(logits[fallback_tid])
        cand_ids = [fallback_tid]
        cand_pieces = [fallback_piece or ""]
        cand_logits = [fallback_logit]

    n = len(cand_ids)
    scaled = np.array(cand_logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    exps = np.exp(scaled)
    probs = exps / np.sum(exps)

    if quant_buckets is not None and quant_buckets > 0:
        q_weights = np.round(probs * quant_buckets).astype(np.int64)
        q_sum = int(np.sum(q_weights))
        if q_sum > 0:
            freqs = [1 + int((int(q_weights[i]) * (M - n)) // q_sum) for i in range(n)]
        else:
            freqs = [1 + int(math.floor(float(probs[i]) * (M - n))) for i in range(n)]
    else:
        freqs = [1 + int(math.floor(float(probs[i]) * (M - n))) for i in range(n)]

    freqs[0] += M - sum(freqs)
    cum = [0] * (n + 1)
    acc = 0
    for i, f in enumerate(freqs):
        acc += f
        cum[i + 1] = acc

    return cand_ids, cand_pieces, cum


def _find_symbol_for_offset(cum: list[int], offset: int) -> int:
    lo = 0
    hi = len(cum) - 2
    while lo <= hi:
        mid = (lo + hi) >> 1
        if cum[mid] <= offset < cum[mid + 1]:
            return mid
        if offset < cum[mid]:
            hi = mid - 1
        else:
            lo = mid + 1
    raise RuntimeError(f"Offset {offset} out of CDF bounds [0, {cum[-1]})")


def encode_message(
    lm: OnnxCausalLM,
    secret: str,
    key: str,
    handle: str = "",
    topic_prompt: str = DEFAULT_TOPIC_PROMPT,
    top_k: int = 64,
    temperature: float = 1.10,
    max_chars: int = 280,
    max_overflow_chars: int = 420,
    finish_sentence: bool = True,
    quant_buckets: Optional[int] = None,
    use_system_prompt: Optional[bool] = None,
) -> EncodeResult:
    """Steganographically encode secret into a natural X post using SPEC.md."""
    t0 = time.perf_counter()
    if use_system_prompt is None:
        use_system_prompt = "birdsong" not in lm.repo_id.lower()
    ciphertext, pad_bytes, payload_len, is_compressed = build_ciphertext_and_pad(
        secret=secret, key=key, handle=handle, topic_prompt=topic_prompt
    )
    ct_bits = bytes_to_bits(ciphertext)
    total_bits = len(ct_bits)
    stream_bits = ct_bits + bytes_to_bits(pad_bytes)

    def get_bit(idx: int) -> int:
        if idx < len(stream_bits):
            return stream_bits[idx]
        return 0

    prompt_text = build_chat_prompt(topic_prompt, use_system_prompt=use_system_prompt)
    prompt_ids = lm.tokenizer.encode(prompt_text, add_special_tokens=False)
    prefix_ids = list(prompt_ids)
    prefix_text = lm.tokenizer.decode(prefix_ids, skip_special_tokens=False)
    generated_text = ""
    gen_token_ids: list[int] = []

    logits, kv_cache, past_len = lm.prefill(prompt_ids)

    low = 0
    high = FULL
    code = 0
    for i in range(PREC):
        code = ((code << 1) | get_bit(i)) & MASK
    bit_idx = PREC
    pending_enc = 0
    committed_bits = 0
    committed_tokens = 0

    # Phase 1: Commit all ciphertext bits
    while committed_bits < total_bits and len(generated_text) < max_overflow_chars:
        cand_ids, cand_pieces, cum = select_candidates_and_cdf(
            lm,
            logits,
            prefix_ids,
            prefix_text,
            generated_text,
            top_k=top_k,
            temperature=temperature,
            quant_buckets=quant_buckets,
        )
        range_val = high - low
        offset = ((code - low + 1) * M - 1) // range_val
        sym = _find_symbol_for_offset(cum, offset)

        high = low + (range_val * cum[sym + 1]) // M
        low = low + (range_val * cum[sym]) // M

        while True:
            if high <= HALF:
                committed_bits += 1 + pending_enc
                pending_enc = 0
            elif low >= HALF:
                committed_bits += 1 + pending_enc
                pending_enc = 0
                code -= HALF
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high <= THREE_QUARTER:
                pending_enc += 1
                code -= QUARTER
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low <<= 1
            high <<= 1
            code = ((code << 1) | get_bit(bit_idx)) & MASK
            bit_idx += 1

        tid = cand_ids[sym]
        piece = cand_pieces[sym]
        gen_token_ids.append(tid)
        prefix_ids.append(tid)
        prefix_text += piece
        generated_text += piece
        committed_tokens += 1

        logits, kv_cache, past_len = lm.step(tid, kv_cache, past_len)

    fits_280 = (committed_bits >= total_bits) and (len(generated_text) <= max_chars)

    # Ensure no trailing space and optionally finish sentence cleanly <= max_chars
    if committed_bits >= total_bits and len(generated_text) <= max_chars:
        if finish_sentence or generated_text.endswith(" "):
            while len(generated_text) < max_chars:
                if not generated_text.endswith(" ") and generated_text.endswith((".", "!", "?")):
                    break
                cand_ids, cand_pieces, cum = select_candidates_and_cdf(
                    lm,
                    logits,
                    prefix_ids,
                    prefix_text,
                    generated_text,
                    top_k=top_k,
                    temperature=temperature,
                    quant_buckets=quant_buckets,
                )
                range_val = high - low
                offset = ((code - low + 1) * M - 1) // range_val
                sym = _find_symbol_for_offset(cum, offset)
                piece = cand_pieces[sym]
                tid = cand_ids[sym]

                if len(generated_text) + len(piece) > max_chars:
                    # Pick highest-probability valid non-space-ending token that fits
                    picked = False
                    for c_tid, c_piece in zip(cand_ids, cand_pieces):
                        if (
                            len(generated_text) + len(c_piece) <= max_chars
                            and not c_piece.endswith(" ")
                        ):
                            tid = c_tid
                            piece = c_piece
                            picked = True
                            break
                    if not picked:
                        break
                    gen_token_ids.append(tid)
                    prefix_ids.append(tid)
                    prefix_text += piece
                    generated_text += piece
                    break

                high = low + (range_val * cum[sym + 1]) // M
                low = low + (range_val * cum[sym]) // M
                while True:
                    if high <= HALF:
                        pass
                    elif low >= HALF:
                        code -= HALF
                        low -= HALF
                        high -= HALF
                    elif low >= QUARTER and high <= THREE_QUARTER:
                        code -= QUARTER
                        low -= QUARTER
                        high -= QUARTER
                    else:
                        break
                    low <<= 1
                    high <<= 1
                    code = ((code << 1) | get_bit(bit_idx)) & MASK
                    bit_idx += 1

                gen_token_ids.append(tid)
                prefix_ids.append(tid)
                prefix_text += piece
                generated_text += piece
                if not finish_sentence and not generated_text.endswith(" "):
                    break
                logits, kv_cache, past_len = lm.step(tid, kv_cache, past_len)

        # Final safety guard if still ending in space (trim only if not needed, else append '.')
        if generated_text.endswith(" "):
            cand_ids, cand_pieces, _ = select_candidates_and_cdf(
                lm,
                logits,
                prefix_ids,
                prefix_text,
                generated_text,
                top_k=top_k,
                temperature=temperature,
                quant_buckets=quant_buckets,
            )
            for c_tid, c_piece in zip(cand_ids, cand_pieces):
                if len(generated_text) + len(c_piece) <= max_chars and not c_piece.endswith(" "):
                    gen_token_ids.append(c_tid)
                    generated_text += c_piece
                    break

    elapsed_s = time.perf_counter() - t0
    bpt = (total_bits / committed_tokens) if committed_tokens > 0 else 0.0
    return EncodeResult(
        cover_text=generated_text,
        secret=secret,
        fits_280=fits_280,
        num_tokens=len(gen_token_ids),
        committed_tokens=committed_tokens,
        total_bits=total_bits,
        bits_per_token=bpt,
        payload_bytes=payload_len,
        used_compression=is_compressed,
        elapsed_s=elapsed_s,
        token_ids=gen_token_ids,
    )


def decode_message(
    lm: OnnxCausalLM,
    cover_text: str,
    key: str,
    handle: str = "",
    topic_prompt: str = DEFAULT_TOPIC_PROMPT,
    top_k: int = 64,
    temperature: float = 1.10,
    quant_buckets: Optional[int] = None,
    use_system_prompt: Optional[bool] = None,
) -> DecodeResult:
    """Decode and authenticate a Birdsong cover tweet per SPEC.md Section 4."""
    t0 = time.perf_counter()
    if use_system_prompt is None:
        use_system_prompt = "birdsong" not in lm.repo_id.lower()
    clean_cover = cover_text.strip()
    prompt_text = build_chat_prompt(topic_prompt, use_system_prompt=use_system_prompt)
    prompt_ids = lm.tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = lm.tokenizer.encode(prompt_text + clean_cover, add_special_tokens=False)

    if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        return DecodeResult(
            ok=False,
            secret=None,
            payload_bytes=None,
            used_compression=None,
            num_tokens_consumed=0,
            emitted_bits=0,
            elapsed_s=time.perf_counter() - t0,
            error="Prompt token prefix mismatch on cover_text",
        )

    target_ids = full_ids[len(prompt_ids) :]
    prefix_ids = list(prompt_ids)
    prefix_text = lm.tokenizer.decode(prefix_ids, skip_special_tokens=False)
    generated_text = ""

    context_salt = normalize_handle(handle) + "\x00" + topic_prompt
    # Max possible single-tweet packet = 3 + 63 = 66 bytes
    keystream = _generate_keystream(key, context_salt, 66)

    logits, kv_cache, past_len = lm.prefill(prompt_ids)

    low = 0
    high = FULL
    pending = 0
    emitted_bits: list[int] = []
    target_total_bits: Optional[int] = None
    header_byte: Optional[int] = None
    mac16_ct: Optional[bytes] = None
    payload_len: Optional[int] = None
    is_compressed: Optional[bool] = None
    tokens_consumed = 0

    def emit_bit_plus_pending(bit: int) -> None:
        nonlocal pending
        emitted_bits.append(bit)
        opp = 1 - bit
        while pending > 0:
            emitted_bits.append(opp)
            pending -= 1

    for tid in target_ids:
        cand_ids, cand_pieces, cum = select_candidates_and_cdf(
            lm,
            logits,
            prefix_ids,
            prefix_text,
            generated_text,
            top_k=top_k,
            temperature=temperature,
            quant_buckets=quant_buckets,
        )
        try:
            sym = cand_ids.index(tid)
        except ValueError:
            return DecodeResult(
                ok=False,
                secret=None,
                payload_bytes=payload_len,
                used_compression=is_compressed,
                num_tokens_consumed=tokens_consumed,
                emitted_bits=len(emitted_bits),
                elapsed_s=time.perf_counter() - t0,
                error=f"Token {tid} ({lm.decode_piece(tid)!r}) not in candidate set at step {tokens_consumed}",
            )

        range_val = high - low
        high = low + (range_val * cum[sym + 1]) // M
        low = low + (range_val * cum[sym]) // M

        while True:
            if high <= HALF:
                emit_bit_plus_pending(0)
            elif low >= HALF:
                emit_bit_plus_pending(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high <= THREE_QUARTER:
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low <<= 1
            high <<= 1

        tokens_consumed += 1
        piece = cand_pieces[sym]
        prefix_ids.append(tid)
        prefix_text += piece
        generated_text += piece

        if target_total_bits is None and len(emitted_bits) >= 24:
            ct_hdr = bits_to_bytes(emitted_bits[:24])
            header_byte = ct_hdr[0] ^ keystream[0]
            mac16_ct = bytes(ct_hdr[i] ^ keystream[i] for i in range(1, 3))
            is_compressed = bool(header_byte & 0x80)
            payload_len = header_byte & 0x3F
            target_total_bits = 24 + 8 * payload_len

        if target_total_bits is not None and len(emitted_bits) >= target_total_bits:
            break

        if tokens_consumed < len(target_ids):
            logits, kv_cache, past_len = lm.step(tid, kv_cache, past_len)

    if target_total_bits is None or len(emitted_bits) < target_total_bits:
        return DecodeResult(
            ok=False,
            secret=None,
            payload_bytes=payload_len,
            used_compression=is_compressed,
            num_tokens_consumed=tokens_consumed,
            emitted_bits=len(emitted_bits),
            elapsed_s=time.perf_counter() - t0,
            error=f"Insufficient bits emitted ({len(emitted_bits)} < {target_total_bits})",
        )

    ct_packet = bits_to_bytes(emitted_bits[:target_total_bits])
    packet = bytes(c ^ k for c, k in zip(ct_packet, keystream[: len(ct_packet)]))
    hdr = packet[0]
    mac_rx = packet[1:3]
    payload = packet[3:]
    expected_mac = _sha256_mac16(key, context_salt, hdr, payload)

    if mac_rx != expected_mac:
        return DecodeResult(
            ok=False,
            secret=None,
            payload_bytes=payload_len,
            used_compression=is_compressed,
            num_tokens_consumed=tokens_consumed,
            emitted_bits=len(emitted_bits),
            elapsed_s=time.perf_counter() - t0,
            error="MAC verification failed",
        )

    try:
        secret = decompress_payload(payload, bool(hdr & 0x80))
    except Exception as exc:
        return DecodeResult(
            ok=False,
            secret=None,
            payload_bytes=payload_len,
            used_compression=bool(hdr & 0x80),
            num_tokens_consumed=tokens_consumed,
            emitted_bits=len(emitted_bits),
            elapsed_s=time.perf_counter() - t0,
            error=f"Decompression/UTF-8 error: {exc}",
        )

    return DecodeResult(
        ok=True,
        secret=secret,
        payload_bytes=len(payload),
        used_compression=bool(hdr & 0x80),
        num_tokens_consumed=tokens_consumed,
        emitted_bits=len(emitted_bits),
        elapsed_s=time.perf_counter() - t0,
    )


if __name__ == "__main__":
    print("Loading SmolLM2-360M-Instruct-ONNX (int8) for self-test...")
    lm = OnnxCausalLM(
        "onnx-community/SmolLM2-360M-Instruct-ONNX",
        "onnx/model_int8.onnx",
    )
    tests = [
        ("meet at 7pm", "shared-secret-key", "@alice"),
        ("Can we move our sync to 4:15pm tomorrow?", "shared-secret-key", ""),
        ("Check gate 4B before boarding.", "another-key", "bob"),
    ]
    for secret, key, handle in tests:
        enc = encode_message(lm, secret, key, handle=handle)
        dec = decode_message(lm, enc.cover_text, key, handle=handle)
        print(f"\nSecret: {secret!r}")
        print(f"Tweet ({len(enc.cover_text)} chars, {enc.bits_per_token:.2f} b/tok, fits280={enc.fits_280}): {enc.cover_text!r}")
        print(f"Decoded ok={dec.ok}: {dec.secret!r} (err={dec.error})")
        assert dec.ok and dec.secret == secret, f"Self-test failed: {dec}"
    # Negative test: wrong key should fail MAC cleanly
    bad = decode_message(lm, enc.cover_text, "wrong-key", handle=handle)
    assert not bad.ok
    print("\nNegative MAC test passed cleanly:", bad.error)
