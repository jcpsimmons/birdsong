# Birdsong

Hide encrypted, MAC-authenticated messages inside ordinary `<= 280`-character X posts using a local fine-tuned **SmolLM2-360M** model and 48-bit arithmetic-coding steganography — with **100% character-for-character recovery** and **zero server calls**.

- **Fine-tuned ONNX weights:** [`drjoshcsimmons/birdsong-smollm2-360m-onnx`](https://huggingface.co/drjoshcsimmons/birdsong-smollm2-360m-onnx) (`364.1 MB` `int8` + `1.45 GB` `fp32`)
- **Wire protocol:** [`SPEC.md`](SPEC.md)
- **Empirical benchmarks:** [`experiments/RESULTS.md`](experiments/RESULTS.md)
- **Made by:** [Plausible Deniability Labs](https://pdl.wtf)

---

## Real Verified Examples (`birdsong-smollm2-360m-onnx`)

All examples below encode to `<= 280` characters and decode back **100% character-for-character**:

| Runtime | Secret Message | Generated X Post (`<= 280` chars) | Decoded |
|---|---|---|---|
| **Wasm `int8`** (`onnxruntime-web`) | `Meet at north pier 9pm!` *(23c)* | `Andy Green is one month away before the first game with the Steelers heading to WinNova on November 13. How do I forget the end of it all. I like my` *(148c)* | Exact match |
| **Node `int8`** (`transformers.js`) | `Meet at 5pm ☕️` *(14c UTF-8)* | `hope all is well in the londons under europe. beng said to do the morning j for my roommate. who does not like anything morning. I will make our favorite cup of iced espresso tomorrow though.` *(191c)* | Exact match |
| **Python `int8`** (`onnxruntime`) | `Please send the invoice before Friday.` *(38c)* | `Were you the one on my 25 hour plane trip to the mountains? It was very fun to see the Rockies again in the morning. That was a 2-3 hour flight. the morning air was 23 miles per second. I was sleeping fine.` *(206c)* | Exact match |
| **Python `int8`** (`onnxruntime`) | `Meet me at the north pier after sunset with the red folder.` *(59c)* | `Loving your review and the response on Monday morning. The morning I woke up feeling sad. Im going out to an 8th in 4th period I don't want to make anyone feel better. Is it possible to give that last piece back to Emily? Why can't I just text to you? And can I go and play Wings?` *(280c)* | Exact match |

Messages longer than one tweet automatically split into numbered thread chunks (`encodeThread` / `decodeThread`) with a 1-byte chunk header inside the encrypted payload.

---

## How It Works

Instead of permuting tokens into unreadable gibberish or rotating lossy sentence vectors off the text manifold, Birdsong embeds ciphertext directly into the **token choices** of a causal language model:

1. **Short-English Smaz compression** ([`smaz_table.json`](packages/core/src/smaz_table.json)) shrinks typical secret messages by **36.2%** (`707 B -> 451 B` across 20 test messages), raising single-tweet fit rate on the stock baseline from `20%` to `65%`.
2. **Compact 3-byte header + MAC16:**
   - Byte 0: `[compressed_flag | threaded_flag | 6-bit payload_len]`
   - Bytes 1–2: 16-bit SHA-256 MAC bound to `(key, @handle, topic_prompt, header, payload)` (rejects wrong keys or tampered words with 1-in-65,536 false-positive rate).
3. **SHA-256 CTR encryption:** XORs the packet with a deterministic keystream derived from `(key, @handle, topic_prompt)` so the bits are uniform 50/50 random noise — preserving the LM's natural token distribution.
4. **48-bit Witten–Neal–Cleary arithmetic coding:** Uses the ciphertext bits as a fractional pointer inside `[0, 1)`. At each step, the LM builds a probability ruler over **X-safe, strictly BPE-roundtrip-verified** candidates (blocking `@`, `#`, `"`, `` ` ``, `<`, `>`, `http`/`www.`, double spaces, and non-ASCII), emitting whichever token the pointer lands on.
5. **Exact decode:** The receiver feeds `cover_text` back into the exact same model and runtime, reconstructs the identical probability slices, extracts the ciphertext bits, verifies `mac16`, decrypts, and decompresses.

---

## Before vs. After Fine-Tuning

Stock `SmolLM2-360M-Instruct-ONNX` suffered from `33.3%` meta-prompt leakage (`"170 characters"`, `"280"`, chatbot framing) and `77.8%` mid-clause cutoffs. LoRA fine-tuning on 8,000 clean `<= 255`-char posts (`birdsong-smollm2-360m-onnx`, leak-free user-only ChatML prompt) evaluated across 20 secret messages (`15–79` chars, `temp=1.10`, `top_k=64`):

| Model (`dtype`) | Single-Tweet Fit (`<=280c`) | Exact Decode Rate | Mean Bits/Token | Clean `.!?` End (`<=280c`) |
|---|---:|---:|---:|---:|
| Stock `SmolLM2-360M-Instruct-ONNX` (`int8`) | `9/20` (`45%`) | `9/9` (`100%`) | `3.19` | `55.6%` |
| **Fine-tuned `birdsong-smollm2-360m-onnx` (`int8`)** | **`15/20` (`75%`)** | **`15/15` (`100%`)** | **`3.80`** | **`100.0%`** |
| **Fine-tuned `birdsong-smollm2-360m-onnx` (`fp32`)** | **`17/20` (`85%`)** | **`17/17` (`100%`)** | **`4.01`** | **`88.2%`** |

*(Full data and methodology in [`experiments/RESULTS.md`](experiments/RESULTS.md).)*

---

## Chrome MV3 Extension Quickstart

Requires **Node.js >= 20** (tested on Node `22.23.5`).

```bash
git clone https://github.com/jcpsimmons/birdsong.git
cd birdsong
npm install
npm test          # 16 unit tests (compression, MAC/packet, 48-bit arithmetic coder, esbuild bundle check)
npm run build:ext # builds self-contained Chrome MV3 bundle + ORT Wasm binaries into extension/dist/
```

To load in Chrome:
1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `birdsong/extension/dist`.
3. Open the **Birdsong** popup → **Model** tab → click **Preload Model** (caches `drjoshcsimmons/birdsong-smollm2-360m-onnx` `int8` ~364 MB in the browser Cache API).
4. Add shared keys in the **Keyring** tab, then use the **Playground** tab or visit `x.com` to encode directly in the compose toolbar and decode inline on timeline posts.

*(Run `npm run test:e2e` to execute the live ONNX round-trip tests against `SmolLM2-135M-Instruct-ONNX` and `drjoshcsimmons/birdsong-smollm2-360m-onnx`.)*

---

## Bring Your Own Model

The Model tab accepts any ONNX causal LM that transformers.js can load, such as `onnx-community/Qwen2.5-0.5B-Instruct`. Pick "Custom model...", then fill in:

- **Hugging Face repo id**: `owner/name`. The repo needs tokenizer files and `onnx/model_<dtype>.onnx` (`model.onnx` for fp32).
- **dtype**: `int8`, `q4f16`, `fp16`, `fp32` or `q4`. It must match a file that exists in the repo.
- **Prompt format**: `chatml-user` (user turn only, like the fine-tuned model), `chatml-system` (stock SmolLM2 with the system prompt), `chat-template` (the tokenizer's own template, user turn only) or `raw` (the vibe text followed by a newline).

Saved custom models appear in the model list and can be removed there. Weights download from huggingface.co into the browser cache. Private or gated repos will fail to load.

Sender and receiver must use the exact same repo, dtype, backend, prompt format and vibe. Any difference changes the token probabilities and decoding fails. Floating point results can differ between backends (Wasm vs WebGPU), so use the same backend on both sides. Only the three built-in models have been checked for determinism. Loading a model from a local folder is not supported.

## Repository Layout

```text
birdsong/
├── SPEC.md                 # Canonical v1 wire protocol, BPE filter, and WNC spec
├── packages/core/          # Browser + Node pure-ESM codec library & tests
├── extension/              # Chrome Manifest V3 extension (offscreen Wasm/WebGPU, X.com UI, popup)
└── experiments/            # Python ONNX reference, LoRA fine-tuning script, and benchmarks
```

---

## Limitations & Determinism Notes

- **Same ONNX Runtime binary required:** Intra-runtime round-trips are **100%** deterministic (`15/15` `int8`, `15/15` `fp32`, `15/15` `q4f16`, and verified end-to-end on `onnxruntime-web` Wasm `int8`), whereas cross-dtype decoding (`q4f16 -> int8`, even with coarse `1/64` probability buckets) is **0%** and different ORT C++ versions (`1.21` vs `1.32`) can drift by `~3e-6` even in FP32. Because Chrome extension users all share the exact bundled `extension/dist/wasm/ort-wasm-simd-threaded.wasm`, `Wasm INT8` is deterministic across extension installs.
- **No error correction on cover text:** Editing, deleting, or rewriting even a single word in a posted tweet invalidates the bitstream and fails `mac16` verification cleanly.
- **Single-tweet capacity:** Practical English capacity is **~35–59 secret characters** in one 280-character post (longer secrets automatically spill into a multi-tweet thread).
- **Research software:** Built for exploring linguistic steganography on modern small LMs; inspect [`SPEC.md`](SPEC.md) before relying on it for high-stakes operational security.
