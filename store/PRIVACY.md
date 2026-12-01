# Birdsong privacy policy

Effective 2026-11-30. Applies to the Birdsong Chrome extension published by Josh Simmons / Plausible Deniability Labs ([pdl.wtf](https://pdl.wtf)). Source code: [github.com/jcpsimmons/birdsong](https://github.com/jcpsimmons/birdsong).

Short version: Birdsong has no servers. It does not collect, transmit, sell, or share your data. The only network traffic it creates is downloading language model files from Hugging Face.

## What Birdsong stores on your computer

Birdsong keeps two things in `chrome.storage.local`, which lives in your Chrome profile on your device:

- **Your keyring.** For each shared key: a label you choose, an optional X handle, and the passphrase itself. Passphrases are stored as you typed them, not encrypted at rest. Anyone with access to your Chrome profile can read them.
- **Your settings.** The selected model, model precision and runtime (WebAssembly or WebGPU), your default "vibe" prompt, and any custom vibes or custom model IDs you have entered.

Chrome also caches the downloaded model files in the browser's Cache Storage for the extension, so the model does not download again on every use.

Uninstalling the extension deletes the keyring, settings, and model cache. You can also delete individual keys in the Keyring tab.

## What Birdsong reads on x.com and twitter.com

Birdsong runs a content script on `https://x.com/*` and `https://twitter.com/*`. It:

- adds a Birdsong button to the post composer and to posts in your timeline;
- reads the text of a post and its author's handle **when you click that post's Birdsong button**, and passes them to the extension's own offscreen page to try decoding with your keys;
- inserts generated text into the composer when you click "Insert into Post". It never clicks Post for you.

That text is processed by the language model inside the extension on your computer. It is not stored, logged, or sent anywhere. Birdsong does not read your direct messages, account settings, cookies, or browsing history, and it does not run on any other site.

## Network requests

Birdsong's code makes no requests to any server run by Plausible Deniability Labs or anyone else, with one exception:

- **Model downloads from Hugging Face.** The first time you use a model (or click Preload Model), the extension downloads that model's configuration, tokenizer, and ONNX weight files from `https://huggingface.co` (Hugging Face may redirect the download to its own content-delivery hosts). The default model, `drjoshcsimmons/birdsong-smollm2-360m-onnx`, is about 364 MB. If you enter a custom model ID, Birdsong downloads that repository's files from Hugging Face the same way.

These are ordinary file downloads. They contain no message text, keys, handles, or post content. Like any web request, Hugging Face receives your IP address and browser user agent and handles them under [its own privacy policy](https://huggingface.co/privacy).

The WebAssembly runtime (ONNX Runtime Web) is bundled inside the extension and is never fetched from a CDN.

## What Birdsong does not do

- No accounts or sign-in.
- No analytics, telemetry, crash reporting, or advertising.
- No sale or transfer of user data to anyone, for any purpose.
- No use of data for credit, lending, or anything unrelated to encoding and decoding messages.
- No remote code. All executable code ships in the extension package.

## Clipboard

When you click a Copy button, Birdsong writes the generated post (or, for "Copy Invite", a key-sharing snippet that includes the passphrase) to your clipboard. It does not read your clipboard. Be careful where you paste an invite: it contains the passphrase.

## Children

Birdsong is not directed at children and collects no data from anyone.

## Changes

If this policy changes, the new version will be published in the extension's GitHub repository with a new effective date. Material changes will also be noted in the release notes.

## Contact

Open an issue at [github.com/jcpsimmons/birdsong/issues](https://github.com/jcpsimmons/birdsong/issues) or use the contact details at [pdl.wtf](https://pdl.wtf).
