# Birdsong Empirical ONNX Experiments — Results & Analysis

Executed on 2026-11-30 against [SPEC.md](../SPEC.md) and [smaz_table.json](../packages/core/src/smaz_table.json) using [compress_py.py](compress_py.py), [stego_onnx.py](stego_onnx.py), and [run_experiments.py](run_experiments.py). Full raw records are saved in [results.json](results.json).

---

## Executive Summary

1. **Exact Codec Round-Trip (Same-Dtype):** **100%** whenever encoding completes within the token/character budget:
   - Exp 1 (`<= 280` chars): `28/28` (`100%`) on `SmolLM2-360M-Instruct-ONNX (int8)` and `37/37` (`100%`) on `SmolLM2-135M-Instruct-ONNX (int8)`, with `0` non-capacity failures across all `216` Exp 1 runs (failures occurred only when the `420`-char overflow cap truncated long payloads before all bits committed).
   - Exp 2: `13/13` (`100%`) for all `<= 280`-char tweets (and `16/16` for all runs finishing under `420` chars).
   - Exp 3: `15/15` (`100%`) for `int8 -> int8`, `q4f16 -> q4f16`, and `fp32 -> fp32`.
2. **Entropy & Single-Tweet Capacity (`SmolLM2-360M-Instruct-ONNX`, `int8`):**
   - At `SPEC.md` default (`temperature=1.10`, `top_k=64`): **`3.371 ± 0.626` bits/token** (`0.800` bits/char, `4.25` chars/token).
   - Practical single-tweet (`<= 280`-char) capacity is **~20–28 compressed payload bytes** (~`31–44` English characters at `temp=1.10`, up to `48` chars / `28` bytes at `temp=1.20`).
3. **Smaz Compression Gain (Exp 2):**
   - Across 20 realistic X secret messages (15–79 chars, `707 B` total), Smaz reduced total payload size to **`451 B`** (**`0.6379` aggregate ratio**, **`0.6547` mean ratio**, `36.2%` byte savings).
   - Single-tweet (`<= 280`-char) fit rate jumped from **`4/20` (`20%`)** with raw UTF-8 to **`13/20` (`65%`)** with Smaz.
4. **Cross-Precision Determinism (Exp 3):**
   - **0/15 (`0%`)** across every mismatched dtype pair (`q4f16 -> int8`, `int8 -> q4f16`, `q4f16 -> fp32`, `fp32 -> int8`).
   - Coarse probability quantization buckets (`1/64`, `1/128`, `1/256`) yielded **`0/15` (`0%`)** for `q4f16 -> int8` because top-64 candidate selection & ordering already diverge on **step 0** (`42/64` set overlap, rank-1 mismatch, mean top-64 logit diff `1.534`). Same-artifact matching (`model_int8.onnx` on Wasm) is mandatory.
5. **Model Quality Verdict:**
   - Stock `SmolLM2-360M-Instruct-ONNX` **exceeds the `>= 2.6` bits/token target** (`3.37 b/tok`), **but is NOT good enough for plausible real-world X posts without fine-tuning**. Across 72 runs, **`33.3%`** leaked meta-prompt phrases (`"170 characters"`, `"280"`, `"Writing just to..."`, `"Here's a thought..."`), **`77.8%`** cut off mid-clause at the 280-char boundary (`22.2%` clean `.`/`!`/`?` endings), and many read like chatbot/assistant prose rather than human tweets. **LoRA fine-tuning on real short X posts is strongly recommended.**

---

## Experiment 1: Tweet Quality & Capacity Sweep

Compared `onnx-community/SmolLM2-360M-Instruct-ONNX` (`onnx/model_int8.onnx`) vs `onnx-community/SmolLM2-135M-Instruct-ONNX` (`onnx/model_int8.onnx`) across:
- **4 topic prompts:**
  1. `Share a casual everyday thought.`
  2. `Mention something nice about your morning coffee.`
  3. `Share a quick observation about technology today.`
  4. `Write a brief thought from an evening walk.`
- **`temperature`:** `[1.0, 1.10, 1.20]`
- **`top_k`:** `[48, 64]`
- **3 grid secrets per cell** (`24`, `41`, `64` chars = `72` grid runs/model) + **12-step capacity ladder** (`15–93` chars at `top_k=64` across all 3 temperatures = `36` ladder runs/model).

### 1.1 Parameter Sweep Summary (`grid_records`, `n=12` per cell)

| Model | Temp | Top-k | Mean Bits/Token | Chars/Tok | Bits/Char | Est. 280c Payload | Meta-Prompt Leak | Clean `.!?` End | Ladder Max Fit (`<=280c`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `360M-int8` | 1.00 | 48 | `3.013 ± 0.59` | 4.25 | 0.711 | ~21 B | 50% | 25% | — |
| `360M-int8` | 1.00 | 64 | `3.288 ± 0.55` | 4.63 | 0.716 | ~22 B | 25% | 17% | 34 chars (20 B) |
| `360M-int8` | **1.10** | 48 | `3.263 ± 0.65` | 4.56 | 0.726 | ~22 B | 42% | 8% | — |
| **`360M-int8`** | **1.10** | **64** | **`3.371 ± 0.63`** | **4.25** | **0.800** | **~24 B** | **25%** | **33%** | **34 chars (20 B)** *(44c / 23B in Exp 2)* |
| `360M-int8` | 1.20 | 48 | `3.459 ± 0.55` | 4.50 | 0.770 | ~23 B | 25% | 25% | — |
| `360M-int8` | 1.20 | 64 | `3.470 ± 0.55` | 4.61 | 0.764 | ~23 B | 33% | 25% | 48 chars (28 B) |
| `135M-int8` | 1.00 | 48 | `3.489 ± 0.38` | 4.56 | 0.770 | ~23 B | 17% | 33% | — |
| `135M-int8` | 1.00 | 64 | `3.523 ± 0.36` | 4.68 | 0.756 | ~23 B | 25% | 25% | 41 chars (21 B) |
| `135M-int8` | 1.10 | 48 | `3.712 ± 0.50` | 4.83 | 0.772 | ~24 B | 17% | 25% | — |
| `135M-int8` | 1.10 | 64 | `3.858 ± 0.36` | 4.61 | 0.839 | ~26 B | 25% | 42% | 41 chars (21 B) |
| `135M-int8` | 1.20 | 48 | `3.699 ± 0.40` | 4.66 | 0.800 | ~25 B | 17% | 33% | — |
| `135M-int8` | 1.20 | 64 | `4.166 ± 0.31` | 4.60 | 0.913 | ~28 B | 8% | 33% | 41 chars (21 B) |

- **Overall `360M-int8` (`n=72`):** `3.311 b/tok`, `33.3%` meta-leak rate, `22.2%` clean punctuation endings.
- **Overall `135M-int8` (`n=72`):** `3.741 b/tok`, `18.1%` meta-leak rate, `31.9%` clean punctuation endings (higher entropy because the smaller model is flatter/less confident, at the cost of noticeably worse coherence).
- **Topic effect (`360M-int8`):**
  - `Share a quick observation about technology today.`: **`3.677 b/tok`**, `11%` meta-leak
  - `Share a casual everyday thought.`: **`3.334 b/tok`**, `39%` meta-leak
  - `Mention something nice about your morning coffee.`: **`3.273 b/tok`**, `67%` meta-leak
  - `Write a brief thought from an evening walk.`: **`2.958 b/tok`**, `17%` meta-leak

### 1.2 Actual `secret -> <=280-char tweet -> decoded` Examples (`360M-int8`)

All 10 examples below decoded bit-for-bit (`decode_ok = True`) and fit within 280 characters:

1. **Topic:** `Share a casual everyday thought.` | `temp=1.20, top_k=64` | `3.22 b/tok` | `28 B` payload | **258 chars**
   - **Secret (48c):** `"let's meet at the north entrance after 5pm today"`
   - **Tweet:** `"Mom and I will be at the diner for breakfast. 170 characters. We're having good coffee and the smell of fresh pie wafting through the diner. It's all gonna be so much fun. 280 cool things to like I might say. Aww. 280 ain't a bad number either! I love these."`
   - **Decoded:** `"let's meet at the north entrance after 5pm today"` *(Note severe prompt leakage: `"170 characters"`, `"280"`)*
2. **Topic:** `Share a casual everyday thought.` | `temp=1.10, top_k=64` | `3.15 b/tok` | `23 B` payload | **280 chars**
   - **Secret (44c):** `"I think the server restarted without issues."`
   - **Tweet:** `"Some time to think, no pressure, yeah? What's on your mind? What's it want you to know? Want to show up and be you. Want to be yourself, yeah? Right on. You got something, you share it. Everyone's different, just like you and me, right? You can be who you are and nothing but what"`
   - **Decoded:** `"I think the server restarted without issues."` *(Mid-clause cutoff at 280c)*
3. **Topic:** `Share a casual everyday thought.` | `temp=1.10, top_k=64` | `3.52 b/tok` | `23 B` payload | **247 chars**
   - **Secret (38c):** `"Please send the invoice before Friday."`
   - **Tweet:** `"I just got from a delicious Greek salad and a wonderful Italian dinner for my family at The Olive and The Brio. Now, I'm itching to make a good cup of French coffee before my work day. Is that anything of the kind? No? How about you? Are you here?"`
   - **Decoded:** `"Please send the invoice before Friday."`
4. **Topic:** `Mention something nice about your morning coffee.` | `temp=1.10, top_k=64` | `3.68 b/tok` | `20 B` payload | **280 chars**
   - **Secret (31c):** `"don't use the main wifi tonight"`
   - **Tweet:** `"Just a few days of sunlight on that coffee. 8am sounds amazing to be brewing. The first coffee in the morning is a blessing after being on the go all day. It's a chance to take a breath again. In the morning I usually sit around in the yard, looking out at the yard and the trees."`
   - **Decoded:** `"don't use the main wifi tonight"`
5. **Topic:** `Mention something nice about your morning coffee.` | `temp=1.10, top_k=64` | `2.80 b/tok` | `18 B` payload | **280 chars**
   - **Secret (27c):** `"the package arrived safely."`
   - **Tweet:** `"I'm glad to hear it. There's a new coffee shop about half a mile from my building that's got a great selection and sounds like a good spot to go for a great cup of coffee. I'd be very happy to tell you more about it because I know right now I do so I can only stand there and wait"`
   - **Decoded:** `"the package arrived safely."` *(Assistant opening `"I'm glad to hear it."` + 280c cutoff)*
6. **Topic:** `Mention something nice about your morning coffee.` | `temp=1.20, top_k=64` | `3.52 b/tok` | `19 B` payload | **278 chars**
   - **Secret (25c):** `"grab coffee at 3pm today?"`
   - **Tweet:** `"Our morning coffee is simply divine. How about the art of good coffee pairing, for instance? I'd love to take you under my wing and whip up a masterpiece for your morning routine. But first, let's take a dip for fresh. Is there too much caffeine in your coffee, or have you been"`
   - **Decoded:** `"grab coffee at 3pm today?"` *(278c cutoff)*
7. **Topic:** `Share a quick observation about technology today.` | `temp=1.10, top_k=64` | `3.80 b/tok` | `25 B` payload | **280 chars**
   - **Secret (41c):** `"The build passed; deploying to prod at 6."`
   - **Tweet:** `"You're on the ball! Technology is a wonderful device that serves many various purposes. Just like how our everyday tools help me today, technology can provide helpful ways to go. There are lots of smart devices we can use. Is that a big question? No, but a shorter one: technology"`
   - **Decoded:** `"The build passed; deploying to prod at 6."` *(Generic essay voice + 280c cutoff)*
8. **Topic:** `Share a quick observation about technology today.` | `temp=1.00, top_k=64` | `4.00 b/tok` | `20 B` payload | **240 chars**
   - **Secret (34c):** `"running late, be there around 6:30"`
   - **Tweet:** `"Most likely, people are distracted from work, busy with their hobbies, in love with one thing or one group, having an exciting party as well as possibly planning a holiday. In the end, people are living on a dream vacation and working hard."`
   - **Decoded:** `"running late, be there around 6:30"`
9. **Topic:** `Share a quick observation about technology today.` | `temp=1.10, top_k=64` | `2.97 b/tok` | `20 B` payload | **280 chars**
   - **Secret (34c):** `"running late, be there around 6:30"`
   - **Tweet:** `"With all the technology we have today, it keeps us in touch and connected, making our lives easy and enjoyable. Our day to day chores, we can just as easily as if we were 1800's as to find the quickest and easiest way to the point we need to be. By we we are talking computers, or"`
   - **Decoded:** `"running late, be there around 6:30"` *(280c cutoff)*
10. **Topic:** `Write a brief thought from an evening walk.` | `temp=1.20, top_k=64` | `2.95 b/tok` | `21 B` payload | **279 chars**
    - **Secret (41c):** `"please send the updated draft before noon"`
    - **Tweet:** `"The cool evening air laps at a street, and the smell of incense wafts out, mingling with the scent of damp earth and the tang of something deep-fried. It's a scene I could've easily forgot if I hadn't walked into it. I remember the sound of dripping rain lapping against my feet,"`
    - **Decoded:** `"please send the updated draft before noon"` *(Trailing comma at 279c)*

For comparison, `135M-int8` produced noticeably stranger outputs at `3.68–4.12 b/tok` (e.g., `"Sometimes I think I was a dog in a cage. I get so frustrated and angry and sad and all day, but then I come back to this yesterday."` and `"I've just been walking through the hall for a year or 220 more minutes as a pretty rough guide..."`).

---

## Experiment 2: Smaz Compression vs Raw UTF-8

Tested 20 realistic X secret messages (15–79 chars) using [compress_py.py](compress_py.py) and `SmolLM2-360M-Instruct-ONNX` (`int8`, `temp=1.10`, `top_k=64`):

- **Total raw UTF-8:** `707 B` (mean `35.35 B`)
- **Total Smaz compressed:** `451 B` (mean `22.55 B`, selected on `20/20` messages)
- **Mean compression ratio:** **`0.6547`** (median **`0.6190`**, aggregate **`0.6379`** — **36.2% byte reduction**)
- **63-byte packet limit:** `19/20` raw vs `20/20` Smaz
- **Single-tweet (`<= 280`-char) fit rate:** **`4/20` (`20%`) raw UTF-8** vs **`13/20` (`65%`) Smaz** (+45 percentage points; raises practical English secret length from ~21–28 chars raw to ~31–44 chars with Smaz).
- **Round-trip decode rate on completed runs:** `16/16` (`100%`).

| # | Chars | Raw | Smaz | Ratio | Raw `<=280c` | Smaz `<=280c` (Cover Chars) | Secret |
|---:|---:|---:|---:|---:|:---:|:---:|---|
| 1 | 15 | 15 B | 13 B | 0.87 | Yes | Yes (218c) | `meet at 8pm ok?` |
| 2 | 18 | 18 B | 12 B | 0.67 | Yes | Yes (234c) | `call me in 10 mins` |
| 3 | 21 | 21 B | 13 B | 0.62 | Yes | Yes (273c) | `check the north gate!` |
| 4 | 25 | 25 B | 17 B | 0.68 | No | Yes (280c) | `running 15 min late sorry` |
| 5 | 27 | 27 B | 16 B | 0.59 | No | Yes (243c) | `bring the blue folder today` |
| 6 | 27 | 27 B | 18 B | 0.67 | No | Yes (280c) | `the package arrived safely.` |
| 7 | 28 | 28 B | 26 B | 0.93 | Yes | No (433c) | `Dinner at Luigi's at 7:30pm?` |
| 8 | 28 | 28 B | 14 B | 0.50 | No | Yes (280c) | `switch to signal before noon` |
| 9 | 32 | 32 B | 28 B | 0.88 | No | Yes (247c) | `Flight UA412 delayed until 19:45` |
| 10 | 31 | 31 B | 20 B | 0.65 | No | Yes (280c) | `don't use the main wifi tonight` |
| 11 | 32 | 32 B | 18 B | 0.56 | No | Yes (279c) | `left the spare key under the mat` |
| 12 | 35 | 35 B | 26 B | 0.74 | No | No (414c) | `Can we move tomorrow's sync to 3pm?` |
| 13 | 38 | 38 B | 23 B | 0.61 | No | Yes (247c) | `Please send the invoice before Friday.` |
| 14 | 38 | 38 B | 23 B | 0.61 | No | No (329c) | `Meet at the coffee shop on 4th street.` |
| 15 | 41 | 41 B | 25 B | 0.61 | No | Yes (280c) | `The build passed; deploying to prod at 6.` |
| 16 | 42 | 42 B | 26 B | 0.62 | No | No (420c) | `Grab milk, eggs, and espresso beans on way` |
| 17 | 44 | 44 B | 23 B | 0.52 | No | Yes (280c) | `I think the server restarted without issues.` |
| 18 | 48 | 48 B | 28 B | 0.58 | No | No (424c) | `Wait at terminal 2 arrivals, wearing a red coat.` |
| 19 | 58 | 58 B | 36 B | 0.62 | No | No (358c) | `Remember to check the backup drives before leaving office.` |
| 20 | 79 | 79 B | 46 B | 0.58 | No | No (420c) | `Hey, did you get a chance to review the contract draft before we sign tomorrow?` |

---

## Experiment 3: Cross-Precision Determinism (`SmolLM2-360M-Instruct-ONNX`)

Tested `onnx/model_int8.onnx`, `onnx/model_q4f16.onnx`, and `onnx/model.onnx` (FP32) across 15 messages (`temp=1.10`, `top_k=64`):

| Encoder -> Decoder | Probability Quantization | Exact Decode Rate | Notes |
|---|---|---:|---|
| `int8 -> int8` | Standard (`M=2^20`) | **15/15 (100.0%)** | Bit-exact deterministic |
| `q4f16 -> q4f16` | Standard (`M=2^20`) | **15/15 (100.0%)** | Deterministic on same CPU EP |
| `fp32 -> fp32` | Standard (`M=2^20`) | **15/15 (100.0%)** | Bit-exact deterministic |
| `q4f16 -> int8` | Standard (`M=2^20`) | **0/15 (0.0%)** | Fails on step 0 |
| `int8 -> q4f16` | Standard (`M=2^20`) | **0/15 (0.0%)** | Fails on step 0 |
| `q4f16 -> fp32` | Standard (`M=2^20`) | **0/15 (0.0%)** | Fails on step 0 |
| `fp32 -> int8` | Standard (`M=2^20`) | **0/15 (0.0%)** | Fails on step 0 |
| `q4f16 -> int8` | Coarse `1/64` buckets | **0/15 (0.0%)** | `int8->int8` 15/15, `q4f16->q4f16` 15/15 |
| `q4f16 -> int8` | Coarse `1/128` buckets | **0/15 (0.0%)** | `int8->int8` 15/15, `q4f16->q4f16` 15/15 |
| `q4f16 -> int8` | Coarse `1/256` buckets | **0/15 (0.0%)** | `int8->int8` 15/15, `q4f16->q4f16` 15/15 |

### Why Coarse Buckets (`1/64`, `1/128`, `1/256`) Do Not Rescue Cross-Dtype Decoding

Step-level diagnostics on the first 5 messages show **`0.000` candidate-set match rate**, **`0.000` candidate-order match rate**, and **`0.000` exact CDF match rate**, with `first_div_step = 0` on every single sample:
- `q4f16` vs `int8`: mean max-logit diff across vocab = `7.533` (`fp32` vs `int8` = `6.390`).
- Direct step-0 inspection (`Share a casual everyday thought.`):
  - Top-64 logit `|diff|`: mean = **`1.534`**, max = **`4.529`**.
  - Top-64 candidate set overlap: **`42/64`**.
  - First rank mismatch: **index 1** (`int8`: `['I', 'The', 'A', '*', 'What', ...]` vs `q4f16`: `['I', 'Sometimes', 'It', 'The', '*', ...]`).

Because `top_k = 64` selects and orders candidates by raw logit before softmax quantization, quantization noise swaps candidate ranks and tail membership at step 0, causing immediate arithmetic-coding desynchronization regardless of probability bucket coarseness.

---

## Model Quality Verdict & Recommendation

- **Capacity / Entropy:** Stock `SmolLM2-360M-Instruct-ONNX (int8)` achieves **`3.37 bits/token`** at `temp=1.10, top_k=64`, comfortably above the `>= 2.6 bits/token` threshold.
- **Naturalness / Opsec Plausibility:** **Not good enough out-of-the-box — LoRA fine-tuning is recommended.**
  1. **Prompt & instruction leakage (`33.3%` overall, `25%` at default):** Stock instruction tuning frequently echoes system constraints (`"170 characters"`, `"280"`, `"Here's a thought..."`, `"Writing just to..."`).
  2. **280-char cutoff rate (`67–92%`):** Stock `360M-Instruct` writes multi-sentence mini-paragraphs that regularly exceed 280 chars (`77.8%` lack `.`/`!`/`?` closure), leaving truncated fragments (`"...nothing but what"`, `"...or have you been"`).
  3. **Assistantese tone:** Phrases like `"I'd be very happy to tell you more about it"` and `"I'd love to take you under my wing"` read like a small chatbot rather than an organic X user.
- **Recommended next step:** Train a lightweight LoRA adapter on `SmolLM2-360M-Instruct` using real single-paragraph, `<= 240`-char human X-style posts (with zero hashtags/links/@mentions and natural 1–2 sentence endings), merge weights before ONNX INT8 export, and keep `model_int8.onnx` as the mandatory cross-device wire format.

---

## Experiment 4: Before vs. After Fine-Tuning (`drjoshcsimmons/birdsong-smollm2-360m-onnx`)

We LoRA fine-tuned `HuggingFaceTB/SmolLM2-360M-Instruct` (`r=16`, `lora_alpha=32`, 2 epochs, assistant-only loss) on 8,000 clean, printable-ASCII, non-URL/mention/hashtag posts (`<= 255` chars, ending in `.`/`!`/`?`) derived from `cardiffnlp/tweet_eval` and `mteb/tweet_sentiment_extraction`, using the leak-free user-only ChatML prompt (`<|im_start|>user\n{topic_prompt}<|im_end|>\n<|im_start|>assistant\n`). We merged and exported both `onnx/model.onnx` (`1.45 GB` FP32) and `onnx/model_int8.onnx` (`364.1 MB` INT8) to [`drjoshcsimmons/birdsong-smollm2-360m-onnx`](https://huggingface.co/drjoshcsimmons/birdsong-smollm2-360m-onnx).

Evaluated head-to-head across the exact 20 Exp 2 secret messages (`15–79` chars, `temp=1.10`, `top_k=64`, [eval_finetuned.py](eval_finetuned.py), [results_finetuned.json](results_finetuned.json)):

| Model (`dtype`) | Single-Tweet Fit (`<=280c`) | Exact Decode Rate | Mean Bits/Token | Meta-Prompt Leak | Clean `.!?` End (`<=280c`) |
|---|---:|---:|---:|---:|---:|
| Stock `SmolLM2-360M-Instruct-ONNX` (`int8`) | `9/20` (`45%`) | `9/9` (`100%`) | `3.19` | `0%` *(on this 20-set; `33.3%` in Exp 1)* | `55.6%` |
| **Fine-tuned `birdsong-smollm2-360m-onnx` (`int8`)** | **`15/20` (`75%`)** | **`15/15` (`100%`)** | **`3.80`** | `5.0%` | **`100.0%`** |
| **Fine-tuned `birdsong-smollm2-360m-onnx` (`fp32`)** | **`17/20` (`85%`)** | **`17/17` (`100%`)** | **`4.01`** | **`0.0%`** | **`88.2%`** |

### Key Takeaways & Verified Examples (`birdsong-smollm2-360m-onnx`, `int8`)
- Single-tweet (`<= 280`-char) fit rate jumped from **`45%` -> `75%` (`int8`) / `85%` (`fp32`)**, fitting secrets up to **59 characters** (`"Meet me at the north pier after sunset with the red folder."`) inside a single 280-character post.
- Clean sentence endings inside 280 chars rose from **`55.6%` -> `100.0%` (`int8`)** and **`88.2%` (`fp32`)**.
- Note: Because the fine-tuning corpus consists of raw public tweets, outputs sound genuinely like real short tweets (including occasional casual slang or raw HTML entities like `&amp;`) rather than chatbot prose.

Selected `secret -> <=280-char post -> 100% exact decoded` examples (`birdsong-smollm2-360m-onnx`, `int8`):
1. **`north pier 9pm` (14c)** -> `Micheal Jackson is the greatest DJ ever and a 2 day tour could be just what the guy needs! Loll 0.` (98c)
2. **`running late, be there around 6:30` (34c)** -> `I feel like I might've hit the jackpot. Lets go to the 1st place to see Drake on November 1st. They just have to win. And I feel like it. LMAO. Wrote it on Friday. I dont actually have an actual fucking date.` (208c)
3. **`Please send the invoice before Friday.` (38c)** -> `Were you the one on my 25 hour plane trip to the mountains? It was very fun to see the Rockies again in the morning. That was a 2-3 hour flight. the morning air was 23 miles per second. I was sleeping fine.` (206c)
4. **`Meet me at the north pier after sunset with the red folder.` (59c)** -> `Loving your review and the response on Monday morning. The morning I woke up feeling sad. Im going out to an 8th in 4th period I don't want to make anyone feel better. Is it possible to give that last piece back to Emily? Why can't I just text to you? And can I go and play Wings?` (280c)
