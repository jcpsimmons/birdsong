# Birdsong Wire Protocol & Codec Specification (v1)

All implementations (JS/TS browser extension in `packages/core/`, Python reference in `experiments/`) MUST implement this exact specification so they are 100% bit-for-bit interoperable.

## 1. Default Model & Prompts

- **Primary model (fine-tuned):** `drjoshcsimmons/birdsong-smollm2-360m-onnx`
  - **Chrome extension default:** `int8` (`onnx/model_int8.onnx`, 364.1 MB) running on bundled ONNX Wasm (`ort-wasm-simd-threaded.wasm`). Bit-identical across all browser extension users running the same bundled Wasm binary.
  - **Cross-runtime exact option:** `fp32` (`onnx/model.onnx`, 1.45 GB). Empirically verified bit-identical (`~1e-5` logits) across Python `onnxruntime`, `onnxruntime-node`, and `onnxruntime-web` Wasm.
  - **Optional stock fallbacks:** `onnx-community/SmolLM2-360M-Instruct-ONNX` (`int8` / `q4f16`) and `onnx-community/SmolLM2-135M-Instruct-ONNX` (`int8`, ~136 MB).
- **Sampling parameters (fixed for v1):**
  - `top_k = 64` (after X-safe + BPE-roundtrip filtering)
  - `temperature = 1.10` (configurable preset constant `DEFAULT_PARAMS`)
  - Frequency scale `M = 1 << 20` (1,048,576)
  - Arithmetic coding precision `PREC = 48` bits (`FULL = 1n << 48n`, `HALF = 1n << 47n`, `QUARTER = 1n << 46n`, `THREE_QUARTER = 3n << 46n`)

- **Chat prompt format:**
  - **Fine-tuned `drjoshcsimmons/birdsong-smollm2-360m-onnx` (leak-free default, no system prompt):**
    ```
    <|im_start|>user
    {topic_prompt}<|im_end|>
    <|im_start|>assistant
    ```
    (with trailing `\n` after `<|im_start|>assistant`).
  - **Stock `onnx-community/SmolLM2-*-Instruct-ONNX` fallback:** prepends `<|im_start|>system\nWrite one short, casual, natural-sounding post for X under 280 characters. No hashtags, no @mentions, no links, no quotes, single paragraph.<|im_end|>\n`.
  - Default `topic_prompt`: `"Share a casual everyday thought."` (so receiver needs ZERO out-of-band prompt agreement, or can select from curated vibe presets).

- **Determinism matrix (empirically measured):**
  - Same ONNX Runtime binary & dtype (`onnxruntime-web` Wasm `int8` bundled in Chrome extension, or identical Python/Node ORT binary with `int8`/`fp32`/`q4f16`): **100% exact decode**.
  - Cross-dtype (`q4f16 -> int8`, `fp32 -> int8`) or cross-version ORT builds (`onnxruntime-node 1.21` vs Python `onnxruntime 1.32`): **not guaranteed compatible** (`int8` kernels differ across x86/Wasm SIMD, and even `fp32` logits drift by `~3e-6`, which shifts `floor(p * 2^20)` by `±1–2` counts). Therefore sender and receiver must share the same extension Wasm runtime (`ort-wasm-simd-threaded.wasm`) and `(modelId, dtype)`.

## 2. X-Safe BPE Candidate Filter

At every step `t`, given `prefix_ids` and `prefix_text` (the exact decoded string of `prefix_ids` with `skip_special_tokens=False`), and `generated_text` (text generated so far):
1. Take top `min(top_k * 4, vocab_size)` raw logits sorted descending (ties broken by **lowest token ID**).
2. Keep a candidate token `tid` iff ALL hold:
   - `tid` is NOT in `special_ids` (no EOS/BOS/ChatML control tokens)
   - `piece = tok.decode([tid], skip_special_tokens=False)` is non-empty and contains no `\ufffd`
   - `piece` is printable ASCII only (`0x20 <= charCode <= 0x7E` for every char) — blocks `\n`, `\r`, `\t`, emojis, smart quotes, zero-width chars
   - `piece` does NOT contain `@`, `#`, `"`, `` ` ``, `<`, `>` (prevents X mentions/hashtags/HTML quirks)
   - If `generated_text` is empty: `piece` must NOT start with whitespace (`' '`)
   - If `generated_text` ends with `' '`: `piece` must NOT start with `' '` (no double spaces)
   - `(generated_text + piece).toLowerCase()` must NOT contain `http` or `www.` (prevents X `t.co` rewriting)
   - **Strict BPE round-trip check:** `tok.encode(prefix_text + piece, add_special_tokens=False)` MUST equal `prefix_ids + [tid]`.
3. Stop once `top_k` valid candidates are collected (fallback to highest non-special candidate if empty).
4. Compute float64 softmax over `logit / temperature` of those `n` candidates:
   - `freqs[i] = 1 + floor(probs[i] * (M - n))`
   - `freqs[0] += M - sum(freqs)`
   - Cumulative array `cum[0] = 0`, `cum[i+1] = cum[i] + freqs[i]`, `cum[n] = M`.

## 3. Packet Format (3-byte overhead for single tweet)

### Payload Compression
- Short-English Smaz-style dictionary compressor using `packages/core/src/smaz_table.json` (array of 254 substrings; codebook indices `0..253`, literal single-byte escape `254` + 1 byte, literal run escape `255` + 1-byte length `1..255` + N bytes).
- `compressed = compress(utf8_bytes)`
- If `compressed.length < utf8_bytes.length`, use `compressed` and set `FLAG_COMPRESSED = 1`, else use raw `utf8_bytes` and `FLAG_COMPRESSED = 0`.

### Single-Tweet Packet (`max 63 payload bytes` per tweet)
- **Byte 0 (`header`):**
  - bit 7 (`0x80`): `FLAG_COMPRESSED` (`1` = compressed, `0` = raw UTF-8)
  - bit 6 (`0x40`): `FLAG_THREADED` (`1` = part of multi-tweet thread, `0` = standalone tweet)
  - bits 0..5 (`0x3F`): `payload_len` (`0..63` bytes; for threaded chunks, byte 0 of `payload_bytes` is `((chunkIdx & 0x0F) << 4) | (totalChunks & 0x0F)` and `payload_len` includes that 1 byte)
- **Bytes 1..2 (`mac16`):** first 2 bytes of `SHA-256(utf8(key) || 0x00 || utf8("mac") || 0x00 || utf8(context_salt) || header_byte || payload_bytes)`
- **Bytes 3..(3 + payload_len - 1):** `payload_bytes`

Total plaintext packet = `3 + payload_len` bytes (`24 + 8 * payload_len` bits).

### Encryption (Uniform Keystream)
- `normalize_handle(h)`: strip leading `@`, lowercase, trim (empty string `""` if anonymous/handle-less mode).
- `context_salt = normalize_handle(handle) + "\x00" + topic_prompt`
- `seed = SHA-256(utf8(key) || 0x00 || utf8("ks") || 0x00 || utf8(context_salt))`
- `keystream` = concatenation of `SHA-256(seed || uint32_be(ctr))` for `ctr = 0, 1, 2, ...`
- `ciphertext = packet XOR keystream[0..len(packet)]`
- Extra padding bits after `ciphertext` = `keystream[len(packet)..len(packet)+64]` (used to flush the 48-bit arithmetic coder register naturally)

## 4. Arithmetic Coding (48-bit Witten-Neal-Cleary, Half-Open `[0, 2^48)`)

- `PREC = 48`, `FULL = 2^48`, `HALF = 2^47`, `QUARTER = 2^46`, `THREE_QUARTER = 3 * 2^46`.
- Initial interval `[low, high) = [0, FULL)`, `range = high - low`, sub-interval update `high = low + (range * cum[sym + 1]) / M`, `low = low + (range * cum[sym]) / M`, renormalization conditions `high <= HALF`, `low >= HALF`, `low >= QUARTER && high <= THREE_QUARTER`, followed by `low <<= 1; high <<= 1`.
- Encoder primes `code` with first 48 bits of `ciphertext_bits + pad_bits`, steps until `bit_idx >= len(ciphertext_bits) + 48`, and optionally finishes the current sentence cleanly (up to 280 chars), never exceeding 280 chars if possible while keeping all committed bits. Note: `cover_text` MUST NOT have trailing spaces.
- Decoder trims `cover_text.trim()`, re-runs the exact same LM + filter + CDF, emits bits via standard `pending` underflow counter:
  - After first 24 bits (3 bytes), XORs bytes 0..2 with `keystream[0..3]` to get `header` + `mac16`, extracts `payload_len = header & 0x3F`.
  - Continues until `24 + 8 * payload_len` bits are emitted.
  - XORs full packet with `keystream`, verifies `mac16` against recomputed `SHA-256`.
  - If `mac16` matches → authentic message! Decompress if `FLAG_COMPRESSED` → UTF-8 decode.
  - If `mac16` fails → NOT a Birdsong post for this key (reject cleanly with 1-in-65,536 false positive rate).
