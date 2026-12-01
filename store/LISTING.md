# Chrome Web Store listing: Birdsong

Everything below maps to a field in the Chrome Web Store Developer Dashboard. Public copy (short description, detailed description, promo tile text) went through the dr-j-voice pass and an unslop pass. Reviewer-facing justifications are written plainly for the review team.

Facts were checked against `extension/manifest.json`, `extension/src/background.js`, `extension/src/offscreen.js`, `extension/src/content.js`, `extension/src/popup.js`, `packages/core/src/prompts.js` and the built `extension/dist/offscreen.js` on 2026-11-30.

---

## Store listing tab

**Name** (from manifest, max 75): `Birdsong`

**Short description / summary** (max 132; the dashboard uses the manifest `description` unless you override it, see "Manifest description" below). 123 characters:

```
Hide an encrypted message inside an ordinary X post. A language model on your computer writes the text. No servers of ours.
```

**Category:** Social & Communication. (Second choice: Privacy & Security. Social & Communication describes what people do with it, and it avoids presenting a research tool as a security product.)

**Language:** English (United States)

### Detailed description

Paste as plain text. The store renders line breaks but not Markdown, so the list markers are plain hyphens.

```
Birdsong hides an encrypted message inside an X post that reads like any other post.

You type the secret, pick a shared passphrase and a vibe, and a small language model running inside the extension writes the post. The hiding happens in how it picks words. At every step the model ranks the likely next tokens, and your encrypted message, read as a stream of bits, decides which token gets used. Arithmetic coding normally turns text into bits. Birdsong runs it backwards and spends bits to choose text. A friend with the same passphrase clicks the Birdsong button under your post, their copy of the model replays the same choices, and the message comes back character for character. Everyone else sees a post about the Steelers or iced espresso, sometimes a slightly strange one.

What it does
- Encode from the X compose box or from the popup's Playground tab. Insert the result into the composer or copy it. Birdsong never clicks Post for you.
- Decode a post with one click. Birdsong tries every key in your keyring.
- One post carries roughly 35 to 59 characters of English. Longer messages split into a numbered thread.
- Each message carries a 16-bit authentication tag tied to the key, the author's handle and the vibe, so a wrong key or an edited post fails cleanly instead of producing garbage.

What runs where
- The default model is a SmolLM2-360M fine-tune trained on 8,000 short posts (drjoshcsimmons/birdsong-smollm2-360m-onnx on Hugging Face).
- The first time you use it, the extension downloads about 364 MB of int8 weights from Hugging Face and Chrome caches them. Encoding and decoding then run on your computer, in WebAssembly, or WebGPU if you pick it.
- The ONNX Runtime WebAssembly files ship inside the extension.
- Keys and settings live in Chrome's local extension storage. There are no accounts, no analytics and no servers of ours.

Limits
- Both people need Birdsong. Decoding depends on the exact same model and runtime, so mixing models or precisions will not decode.
- Change one word of a post and the message is gone.
- The protection is only as strong as your passphrase. Use a long one, and share it somewhere other than X.
- This is research software. The wire format is documented in SPEC.md on GitHub; read it before you trust Birdsong with anything that could get someone hurt.

Open source under the MIT license: https://github.com/jcpsimmons/birdsong
Made by Josh Simmons at Plausible Deniability Labs: https://pdl.wtf
```

### Graphics

| Asset | Size | File |
| --- | --- | --- |
| Store icon | 128x128 PNG | `extension/icons/icon128.png` (pixel art; the artwork already fills the canvas, so check it in the dashboard preview; Google recommends a 96x96 glyph inside 16 px of transparent padding) |
| Screenshots (1-5) | 1280x800 | `store/assets/screenshot-*.png`, regenerate after the popup restyle: `npm run store:assets -- --screenshots` |
| Small promo tile (required) | 440x280 | `store/assets/promo-small-440x280.png` |
| Marquee promo tile (optional) | 1400x560 | `store/assets/promo-marquee-1400x560.png` |

Promo tile copy (also voice-checked): "BIRDSONG", "Hide an encrypted message inside an ordinary X post.", "A language model on your machine writes the post. Your encrypted bits pick every word.", "runs locally. no servers of ours.", "364 MB model, fetched once from Hugging Face". The marquee shows a real round trip from the README (148-character post, secret "Meet at north pier 9pm!").

A screenshot of the X composer with the Birdsong popover open would make a strong fourth image. That has to be captured by hand on a logged-in X session (use a throwaway account and keep real handles out of frame).

### URLs

- **Official URL / homepage:** https://pdl.wtf (requires verifying pdl.wtf in Google Search Console under the same Google account; otherwise leave Official URL blank and use the homepage field)
- **Homepage URL:** https://github.com/jcpsimmons/birdsong
- **Support URL:** https://github.com/jcpsimmons/birdsong/issues
- **Privacy policy URL:** https://github.com/jcpsimmons/birdsong/blob/master/store/PRIVACY.md (live once this folder is committed and pushed; a copy at a pdl.wtf URL would look better to reviewers)

---

## Privacy practices tab

### Single purpose

```
Birdsong encodes a short text message the user types into an ordinary-looking X post using a language model that runs locally in the extension, and decodes such posts back into the message for users who hold the shared passphrase.
```

### Permission justifications

Re-read `extension/manifest.json` on 2026-11-30 after the other branches' edits. Current permissions: `storage`, `offscreen`; host permissions: `https://x.com/*`, `https://twitter.com/*`; web_accessible_resources: `wasm/*` (all URLs) and `fonts/*` (X only). Web-accessible resources need no justification box, but see review risk 6. If a later build adds a permission, add a justification here before uploading or the review will stall.

**storage**
```
Stores the user's keyring (key labels, optional X handles and shared passphrases) and settings (selected model, precision, runtime, default and custom vibe prompts) in chrome.storage.local. Nothing is synced or transmitted.
```

**offscreen**
```
Encoding and decoding run a local language model with ONNX Runtime Web, which loads its WebAssembly runtime through dynamic import() and can compute for many seconds. An MV3 service worker cannot use dynamic import() and may be terminated mid-run, so Birdsong creates one offscreen document (reason: WORKERS) that loads the model and runs the encode and decode computations. The offscreen document has no visible UI and makes no network requests other than downloading model files from huggingface.co.
```

**Host permission: https://x.com/\* and https://twitter.com/\***
```
The content script adds a Birdsong button to the X post composer and to posts in the timeline. When the user clicks it, the script reads that post's text and author handle to attempt a local decode, or inserts the generated post into the composer. It runs only on X (x.com and the legacy twitter.com domain) and does not read other pages.
```

**Remote code:** select **"No, I am not using remote code."** Justification, if asked:
```
All JavaScript and WebAssembly ships in the package. ONNX Runtime Web .wasm/.mjs files are bundled under wasm/ and loaded from the extension origin (wasmPaths is set to chrome.runtime.getURL('wasm/'), overriding the library's CDN default). The extension downloads language model weights, tokenizer and config files from huggingface.co; these are data (ONNX graphs and JSON), not code. A model's chat template is evaluated by a bundled Jinja interpreter, not by eval. The CSP is "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'": 'wasm-unsafe-eval' is required to compile the bundled WebAssembly runtime and does not allow JavaScript eval.
```

### Data usage disclosures

The form asks what user data the extension **collects**, meaning data that leaves the device to the developer or a third party. Birdsong sends none of the listed categories anywhere, so the accurate answer is to leave every box unchecked:

| Category | Check? | Why |
| --- | --- | --- |
| Personally identifiable information | No | Not collected. |
| Health information | No | |
| Financial and payment information | No | |
| Authentication information | No | Shared passphrases are stored only in chrome.storage.local and never transmitted. They are message keys, not account credentials. |
| Personal communications | No | Messages are encoded and decoded locally. Nothing is sent. |
| Location | No | |
| Web history | No | |
| User activity | No | No clicks, keystrokes or usage are recorded or sent. |
| Website content | No | Post text on X is read locally, on click, and never leaves the device. |

Then tick all three certifications:

- I do not sell or transfer user data to third parties, outside of the approved use cases.
- I do not use or transfer user data for purposes that are unrelated to my item's single purpose.
- I do not use or transfer user data to determine creditworthiness or for lending purposes.

If a reviewer pushes back that passphrases or post text are "handled," the conservative fallback is to tick **Authentication information** and **Website content** and keep the privacy policy as written (it already says both stay on the device). Do not tick anything to look cautious on the first submission; inaccurate disclosures are their own policy violation.

---

## Manifest description

Current (manifest.json, 104 chars):

> Hide encrypted messages inside natural X posts using local SmolLM2 arithmetic-coding steganography.

It is accurate but reads like a paper title, and "steganography" is the word most likely to trigger extra scrutiny without explaining anything to a normal user. Suggested replacement (not applied, 123 chars, same as the short description above):

```
Hide an encrypted message inside an ordinary X post. A language model on your computer writes the text. No servers of ours.
```

**homepage_url:** worth adding (`"homepage_url": "https://github.com/jcpsimmons/birdsong"`). Chrome shows it as the "Website" link on the extension's details page, and it gives reviewers the source in one click. Not applied because manifest.json is being edited by another branch right now.

---

## Review risks, honestly

1. **"Hide messages" reads like evasion.** The store's policies do not ban steganography or encryption, but reviewers look hard at anything that sounds like hiding behavior from a platform or from users. What protects the listing is being boring and specific: the description says exactly what the extension does, that it never posts on the user's behalf, that it only runs on X, and that it is open source. Avoid words like "undetectable," "bypass," "evade moderation," "covert" or "untraceable" anywhere in the listing, screenshots or promo art. None of the current copy uses them. Expect a manual review, which can take several days to a few weeks for a new developer account.

2. **Deceptive behavior / misrepresentation.** The extension must do what the listing says and nothing more. It does: no hidden network calls (verified, only huggingface.co model fetches), no auto-posting, no data collection. Keep the listing claims inside what the code does. In particular do not claim "end-to-end encryption" or "secure messaging"; the README calls it research software and the listing says so.

3. **X platform rules.** Generated text posted to X is the user's action, but a reviewer may ask whether the extension facilitates spam or inauthentic activity. It generates one post (or one thread) per user click and inserts it into the composer; the user posts it. Say that if asked.

4. **The 364 MB model download.** Large downloads are allowed, but reviewers sometimes flag "downloads additional components." It is model data from a public Hugging Face repo, cached by Chrome, triggered by the user (Preload Model, or first encode/decode). The remote-code answer above covers it. It also helps users to say the size up front, which the description does.

5. **Unpinned model revision.** Models load from the Hugging Face `main` branch. If the repo's weights change, every installed copy picks up the change and old posts stop decoding. Pinning a revision (commit hash) in `packages/core` would fix determinism and gives a clean answer if a reviewer asks how the downloaded content is controlled. Not a blocker for review, but worth doing before 1.0.

6. **web_accessible_resources: `wasm/*` to `<all_urls>`.** Any website can load the bundled WebAssembly files from the extension, which lets sites detect that Birdsong is installed. That is a privacy footgun for a tool whose users may not want to be identified. The offscreen document loads them from the extension origin, which does not need this entry. Suggest removing the block (or narrowing `matches` to x.com) and retesting. The restyle also added `fonts/*` for x.com and twitter.com so content.css can load the 437 font; that one is needed, but it means x.com itself can probe for the font URL and tell Birdsong is installed. Inlining the font into content.css as a data: URL would close that and drop the second entry. Not applied here because manifest.json belongs to another branch.

7. **Custom model support.** Users can type any Hugging Face repo ID. Those files are still data loaded through the same path, but a reviewer may ask. The remote-code statement covers it; keep custom models on huggingface.co only.

8. **Content script on X.** Host permissions on a major social site get a closer look. The scope is two domains, and the script only reads a post when the user clicks its button. Do not broaden host permissions.

9. **Icon padding.** The 128 px icon art runs to the canvas edge. Google's guidelines want a 96x96 glyph with transparent padding. It will not block review but it can look cramped in the store grid.
