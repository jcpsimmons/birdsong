/**
 * BirdsongEngine: end-to-end steganographic tweet encoder & decoder powered by
 * @huggingface/transformers (ONNX Wasm / WebGPU in browser, ONNX CPU in Node 22).
 */

import { AutoModelForCausalLM, AutoTokenizer, Tensor, env } from '@huggingface/transformers';
import {
  ArithDecoder,
  ArithEncoder,
  bitsToBytes,
  buildCdfFromLogits,
  bytesToBits,
  filterSafeCandidates,
} from './arith.js';
import { packText, unpackText } from './compress.js';
import { deriveKeystream, normalizeHandle } from './crypto.js';
import { decodePacket, encodePacket, splitIntoPackets } from './packet.js';
import { DEFAULT_PARAMS, DEFAULT_TOPIC, formatSmolLM2Prompt, resolveTopicPrompt, resolvePromptFormat } from './prompts.js';

const MAX_ENCODE_STEPS = 220;
const MAX_SINGLE_PACKET_BYTES = 66; // 3-byte header+MAC + 63-byte max payload
const SENTENCE_END_RE = /[.!?]$/;

/**
 * Extract the last token's logit vector as a CPU Float32Array / Float64Array.
 * Handles both CPU tensors and WebGPU buffer-backed tensors.
 *
 * @param {Tensor} logitsTensor
 * @returns {Promise<Float32Array|Float64Array|number[]>}
 */
async function extractLastLogits(logitsTensor) {
  const dims = logitsTensor.dims; // [batch, seqLen, vocabSize]
  const seqLen = dims[1];
  const vocabSize = dims[2];
  const data =
    logitsTensor.location === 'gpu-buffer' ? await logitsTensor.getData() : logitsTensor.data;
  const start = (seqLen - 1) * vocabSize;
  return data.subarray(start, start + vocabSize);
}

/**
 * Dispose GPU buffers on pastKeyValues if running on WebGPU.
 * @param {Record<string, Tensor>|null} pkvs
 */
function disposePastKeyValues(pkvs) {
  if (!pkvs) return;
  for (const t of Object.values(pkvs)) {
    if (t && t.location === 'gpu-buffer' && typeof t.dispose === 'function') {
      t.dispose();
    }
  }
}

/**
 * Determine effective ONNX execution provider for @huggingface/transformers.
 * Maps 'wasm' -> 'cpu' when running inside Node.js (where onnxruntime-node only
 * accepts 'cpu' / 'cuda'), while keeping 'wasm' in browser/offscreen environments.
 *
 * @param {string} requestedDevice
 * @returns {string}
 */
function resolveRuntimeDevice(requestedDevice) {
  const isNode =
    typeof process !== 'undefined' &&
    Boolean(process.versions?.node) &&
    typeof window === 'undefined' &&
    typeof self === 'undefined';
  if (isNode && requestedDevice === 'wasm') {
    return 'cpu';
  }
  return requestedDevice;
}

export class BirdsongEngine {
  /**
   * @param {{
   *   modelId?: string,
   *   dtype?: string,
   *   promptFormat?: string,
   *   device?: string,
   *   wasmPaths?: string|object|null,
   *   onProgress?: Function|null,
   * }} [opts]
   */
  constructor({
    modelId = DEFAULT_PARAMS.modelId,
    dtype = DEFAULT_PARAMS.dtype,
    promptFormat = undefined,
    device = DEFAULT_PARAMS.device,
    wasmPaths = null,
    onProgress = null,
  } = {}) {
    this.modelId = modelId;
    this.dtype = dtype;
    this.promptFormat = promptFormat;
    this.device = device;
    this.wasmPaths = wasmPaths;
    this.onProgress = onProgress;

    this.loaded = false;
    this.loadSeconds = 0;
    this.tokenizer = null;
    this.model = null;
    this.specialIds = new Set();
  }

  /**
   * Build the prompt string for a topic using this engine's prompt format.
   * @param {string} topicPrompt
   * @returns {string}
   */
  _promptText(topicPrompt) {
    const format = resolvePromptFormat({ promptFormat: this.promptFormat, modelId: this.modelId });
    if (format === 'chat-template') {
      if (!this.tokenizer?.chat_template && !this.tokenizer?.apply_chat_template) {
        throw new Error('This model has no chat template; pick another prompt format.');
      }
      try {
        return this.tokenizer.apply_chat_template(
          [{ role: 'user', content: resolveTopicPrompt(topicPrompt) }],
          { tokenize: false, add_generation_prompt: true },
        );
      } catch (err) {
        throw new Error(`This model has no usable chat template (${err?.message || err}); pick another prompt format.`);
      }
    }
    return formatSmolLM2Prompt(topicPrompt, { modelId: this.modelId, promptFormat: format });
  }

  /**
   * Load the tokenizer and causal LM model weights.
   */
  async load() {
    if (this.loaded) return;

    const t0 = performance.now();
    if (this.wasmPaths && env?.backends?.onnx?.wasm) {
      env.backends.onnx.wasm.wasmPaths = this.wasmPaths;
    }

    const progressCallback = this.onProgress ?? undefined;
    const runtimeDevice = resolveRuntimeDevice(this.device);

    this.tokenizer = await AutoTokenizer.from_pretrained(this.modelId, {
      progress_callback: progressCallback,
    });
    this.model = await AutoModelForCausalLM.from_pretrained(this.modelId, {
      dtype: this.dtype,
      device: runtimeDevice,
      progress_callback: progressCallback,
    });

    const specialSet = new Set(this.tokenizer.all_special_ids ?? []);
    for (const id of [
      this.tokenizer.bos_token_id,
      this.tokenizer.eos_token_id,
      this.tokenizer.pad_token_id,
      this.tokenizer.unk_token_id,
    ]) {
      if (typeof id === 'number') specialSet.add(id);
    }
    this.specialIds = specialSet;

    this.loadSeconds = (performance.now() - t0) / 1000;
    this.loaded = true;
  }

  /**
   * Run the initial forward pass on promptIds and return { pastKeyValues, logitsData }.
   * @param {number[]} promptIds
   */
  async _prefill(promptIds) {
    const bigIds = new BigInt64Array(promptIds.length);
    for (let i = 0; i < promptIds.length; i++) {
      bigIds[i] = BigInt(promptIds[i]);
    }
    const inputIds = new Tensor('int64', bigIds, [1, promptIds.length]);
    const attentionMask = new Tensor(
      'int64',
      new BigInt64Array(promptIds.length).fill(1n),
      [1, promptIds.length],
    );
    const outputs = await this.model({
      input_ids: inputIds,
      attention_mask: attentionMask,
    });
    const pastKeyValues = this.model.getPastKeyValues(outputs, null);
    const logitsData = await extractLastLogits(outputs.logits);
    if (outputs.logits?.location === 'gpu-buffer') {
      outputs.logits.dispose();
    }
    return { pastKeyValues, logitsData };
  }

  /**
   * Run one incremental KV-cached forward step for tokenId.
   * @param {number} tokenId
   * @param {number} totalSeqLen
   * @param {Record<string, Tensor>} pastKeyValues
   */
  async _stepModel(tokenId, totalSeqLen, pastKeyValues) {
    const inputIds = new Tensor('int64', new BigInt64Array([BigInt(tokenId)]), [1, 1]);
    const attentionMask = new Tensor(
      'int64',
      new BigInt64Array(totalSeqLen).fill(1n),
      [1, totalSeqLen],
    );
    const outputs = await this.model({
      input_ids: inputIds,
      attention_mask: attentionMask,
      past_key_values: pastKeyValues,
    });
    const nextPkvs = this.model.getPastKeyValues(outputs, pastKeyValues);
    const logitsData = await extractLastLogits(outputs.logits);
    if (outputs.logits?.location === 'gpu-buffer') {
      outputs.logits.dispose();
    }
    return { pastKeyValues: nextPkvs, logitsData };
  }

  /**
   * Encode an already-framed wire packet into a natural X post coverText.
   *
   * @private
   */
  async _encodePacket(
    packetBytes,
    {
      key,
      handle = '',
      topicPrompt,
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
      maxChars = DEFAULT_PARAMS.maxChars,
      originalBytes,
      compressed,
    },
  ) {
    const t0 = performance.now();
    const ciphertextBitsLen = packetBytes.length * 8;
    const keystream = await deriveKeystream(key, handle, topicPrompt, packetBytes.length + 64);

    const ciphertext = new Uint8Array(packetBytes.length);
    for (let i = 0; i < packetBytes.length; i++) {
      ciphertext[i] = packetBytes[i] ^ keystream[i];
    }

    const padBytes = keystream.subarray(packetBytes.length);
    const bitstream = bytesToBits(ciphertext).concat(bytesToBits(padBytes));
    const encoder = new ArithEncoder(bitstream);

    const promptText = this._promptText(topicPrompt);
    const promptIds = this.tokenizer.encode(promptText, { add_special_tokens: false });
    const prefixIds = [...promptIds];
    let prefixText = this.tokenizer.decode(prefixIds, {
      skip_special_tokens: false,
      clean_up_tokenization_spaces: false,
    });
    let generatedText = '';
    let tokensUsed = 0;
    let infoBitsTotal = 0;

    let { pastKeyValues, logitsData } = await this._prefill(promptIds);

    try {
      for (let step = 0; step < MAX_ENCODE_STEPS; step++) {
        const committed = encoder.emittedCount >= ciphertextBitsLen;
        const cleanEnd = generatedText.length > 0 && !generatedText.endsWith(' ');

        if (committed && cleanEnd) {
          if (SENTENCE_END_RE.test(generatedText) || generatedText.length >= maxChars - 10) {
            break;
          }
        }

        const cands = filterSafeCandidates(
          logitsData,
          prefixIds,
          prefixText,
          generatedText,
          this.tokenizer,
          this.specialIds,
          topK,
        );
        const candLogits = new Float64Array(cands.length);
        for (let i = 0; i < cands.length; i++) candLogits[i] = cands[i].logit;

        const cum = buildCdfFromLogits(candLogits, temperature);
        const idx = encoder.encodeSymbol(cum);
        const chosen = cands[idx];

        // During optional sentence-finishing, never exceed maxChars once we have a clean non-space ending.
        if (committed && cleanEnd && generatedText.length + chosen.piece.length > maxChars) {
          break;
        }

        const freq = cum[idx + 1] - cum[idx];
        infoBitsTotal += -Math.log2(freq / cum[cands.length]);

        prefixIds.push(chosen.id);
        prefixText += chosen.piece;
        generatedText += chosen.piece;
        tokensUsed++;

        const next = await this._stepModel(chosen.id, prefixIds.length, pastKeyValues);
        pastKeyValues = next.pastKeyValues;
        logitsData = next.logitsData;
      }
    } finally {
      disposePastKeyValues(pastKeyValues);
    }

    const coverText = generatedText.trimEnd();
    const bitsUsed = ciphertextBitsLen;
    const capacityBits = Math.max(bitsUsed, Math.round(infoBitsTotal));
    const bitsPerToken = tokensUsed > 0 ? Number((bitsUsed / tokensUsed).toFixed(2)) : 0;

    return {
      coverText,
      bitsUsed,
      capacityBits,
      tokensUsed,
      bitsPerToken,
      compressed,
      originalBytes,
      packetBytes: packetBytes.length,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  /**
   * Extract arithmetic-coded bitstream from coverText under a given topicPrompt.
   * Stops early once stopAtBits (or max single packet bits) is reached, or returns
   * an error string if the cover text does not match the model's safe candidate tree.
   *
   * @private
   */
  async _extractBitsFromCover(
    coverText,
    {
      topicPrompt,
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
      onBitsProgress = null,
      maxBits = MAX_SINGLE_PACKET_BYTES * 8,
    },
  ) {
    const cleanCover = String(coverText ?? '').trim();
    if (!cleanCover) {
      return { ok: false, bits: [], error: 'Empty cover text' };
    }

    const promptText = this._promptText(topicPrompt);
    const promptIds = this.tokenizer.encode(promptText, { add_special_tokens: false });
    const fullIds = this.tokenizer.encode(promptText + cleanCover, { add_special_tokens: false });

    if (fullIds.length <= promptIds.length) {
      return { ok: false, bits: [], error: 'Cover text too short or prompt mismatch' };
    }
    for (let i = 0; i < promptIds.length; i++) {
      if (fullIds[i] !== promptIds[i]) {
        return { ok: false, bits: [], error: 'Prompt prefix mismatch (not a Birdsong post)' };
      }
    }

    const coverIds = fullIds.slice(promptIds.length);
    const prefixIds = [...promptIds];
    let prefixText = this.tokenizer.decode(prefixIds, {
      skip_special_tokens: false,
      clean_up_tokenization_spaces: false,
    });
    let generatedText = '';

    const decoder = new ArithDecoder();
    let { pastKeyValues, logitsData } = await this._prefill(promptIds);
    let targetBits = maxBits;

    try {
      for (let step = 0; step < coverIds.length; step++) {
        const tid = coverIds[step];
        const cands = filterSafeCandidates(
          logitsData,
          prefixIds,
          prefixText,
          generatedText,
          this.tokenizer,
          this.specialIds,
          topK,
        );

        let idx = -1;
        for (let i = 0; i < cands.length; i++) {
          if (cands[i].id === tid) {
            idx = i;
            break;
          }
        }
        if (idx === -1) {
          return {
            ok: false,
            bits: decoder.bits,
            error: 'Token not in candidate set (tampered or non-Birdsong post)',
          };
        }

        const candLogits = new Float64Array(cands.length);
        for (let i = 0; i < cands.length; i++) candLogits[i] = cands[i].logit;
        const cum = buildCdfFromLogits(candLogits, temperature);

        decoder.decodeSymbol(cum, idx);

        if (onBitsProgress) {
          const maybeTarget = onBitsProgress(decoder.bits);
          if (typeof maybeTarget === 'number' && maybeTarget < targetBits) {
            targetBits = maybeTarget;
          }
        }

        if (decoder.bits.length >= targetBits) {
          break;
        }

        if (step + 1 < coverIds.length) {
          const chosen = cands[idx];
          prefixIds.push(chosen.id);
          prefixText += chosen.piece;
          generatedText += chosen.piece;

          const next = await this._stepModel(chosen.id, prefixIds.length, pastKeyValues);
          pastKeyValues = next.pastKeyValues;
          logitsData = next.logitsData;
        }
      }
    } finally {
      disposePastKeyValues(pastKeyValues);
    }

    return { ok: true, bits: decoder.bits };
  }

  /**
   * Decrypt and verify MAC16 against an already-extracted bitstream.
   * @private
   */
  async _decryptBits(bits, { key, handle, topicPrompt, keystream = null }) {
    if (bits.length < 24) {
      return {
        ok: false,
        message: null,
        compressed: false,
        threaded: false,
        chunkIndex: 0,
        totalChunks: 1,
        error: 'Incomplete Birdsong header (< 24 bits)',
      };
    }

    const ks = keystream ?? (await deriveKeystream(key, handle, topicPrompt, MAX_SINGLE_PACKET_BYTES));
    const headerCipherByte = bitsToBytes(bits.slice(0, 8))[0];
    const headerByte = headerCipherByte ^ ks[0];
    const payloadLen = headerByte & 0x3f;
    const expectedBits = 24 + 8 * payloadLen;

    if (bits.length < expectedBits) {
      return {
        ok: false,
        message: null,
        compressed: Boolean(headerByte & 0x80),
        threaded: Boolean(headerByte & 0x40),
        chunkIndex: 0,
        totalChunks: 1,
        error: `Incomplete Birdsong packet (need ${expectedBits} bits, got ${bits.length})`,
      };
    }

    const cipherBytes = bitsToBytes(bits.slice(0, expectedBits));
    const packetBytes = new Uint8Array(cipherBytes.length);
    for (let i = 0; i < cipherBytes.length; i++) {
      packetBytes[i] = cipherBytes[i] ^ ks[i];
    }

    return decodePacket(packetBytes, { key, handle, topicPrompt });
  }

  /**
   * Encode a short secret message into a natural <=280-char X post.
   *
   * @param {string} message
   * @param {{
   *   key: string,
   *   handle?: string,
   *   topic?: string,
   *   temperature?: number,
   *   topK?: number,
   *   maxChars?: number,
   * }} opts
   */
  async encode(
    message,
    {
      key,
      handle = '',
      topic = DEFAULT_TOPIC,
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
      maxChars = DEFAULT_PARAMS.maxChars,
    },
  ) {
    if (!this.loaded) await this.load();

    const topicPrompt = resolveTopicPrompt(topic);
    const { compressed, originalBytes } = packText(message);
    const packetBytes = await encodePacket(message, { key, handle, topicPrompt });

    return this._encodePacket(packetBytes, {
      key,
      handle,
      topicPrompt,
      temperature,
      topK,
      maxChars,
      originalBytes,
      compressed,
    });
  }

  /**
   * Decode a Birdsong X post back into the hidden message, authenticating MAC16.
   *
   * @param {string} coverText
   * @param {{
   *   key: string,
   *   handle?: string,
   *   topic?: string,
   *   temperature?: number,
   *   topK?: number,
   * }} opts
   */
  async decode(
    coverText,
    {
      key,
      handle = '',
      topic = DEFAULT_TOPIC,
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
    },
  ) {
    if (!this.loaded) await this.load();

    const topicPrompt = resolveTopicPrompt(topic);
    const ks = await deriveKeystream(key, handle, topicPrompt, MAX_SINGLE_PACKET_BYTES);

    let knownTargetBits = MAX_SINGLE_PACKET_BYTES * 8;
    let headerChecked = false;

    const extracted = await this._extractBitsFromCover(coverText, {
      topicPrompt,
      temperature,
      topK,
      onBitsProgress: (bits) => {
        if (!headerChecked && bits.length >= 24) {
          headerChecked = true;
          const headerCipher = bitsToBytes(bits.slice(0, 8))[0];
          const headerByte = headerCipher ^ ks[0];
          const payloadLen = headerByte & 0x3f;
          knownTargetBits = 24 + 8 * payloadLen;
          return knownTargetBits;
        }
        return undefined;
      },
    });

    if (!extracted.ok) {
      return {
        ok: false,
        message: null,
        compressed: false,
        threaded: false,
        chunkIndex: 0,
        totalChunks: 1,
        error: extracted.error,
      };
    }

    const res = await this._decryptBits(extracted.bits, {
      key,
      handle,
      topicPrompt,
      keystream: ks,
    });

    return {
      ok: res.ok,
      message: res.message,
      compressed: res.compressed,
      threaded: res.threaded,
      chunkIndex: res.chunkIndex,
      totalChunks: res.totalChunks,
      chunkBytes: res.chunkBytes,
      error: res.error ?? null,
    };
  }

  /**
   * Encode a longer message across a multi-tweet thread.
   *
   * @param {string} message
   * @param {object} opts
   */
  async encodeThread(message, opts = {}) {
    if (!this.loaded) await this.load();

    const t0 = performance.now();
    const {
      key,
      handle = '',
      topic = DEFAULT_TOPIC,
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
      maxChars = DEFAULT_PARAMS.maxChars,
      maxPayloadBytes = null,
    } = opts;

    const topicPrompt = resolveTopicPrompt(topic);
    const autoFit = maxPayloadBytes == null;
    let chunkBudget = autoFit ? 28 : maxPayloadBytes;

    for (let attempt = 0; attempt < 4; attempt++) {
      const chunks = splitIntoPackets(message, chunkBudget);

      if (chunks.length === 1 && !chunks[0].threaded) {
        const single = await this.encode(message, {
          key,
          handle,
          topic: topicPrompt,
          temperature,
          topK,
          maxChars,
        });
        if (!autoFit || single.coverText.length <= maxChars || chunkBudget <= 12 || attempt === 3) {
          return {
            tweets: [single.coverText],
            totalChunks: 1,
            elapsedMs: single.elapsedMs,
          };
        }
        chunkBudget = Math.max(12, Math.floor(chunkBudget * 0.75));
        continue;
      }

      const tweets = [];
      let oversized = false;
      for (const chunk of chunks) {
        const packetBytes = await encodePacket(chunk, { key, handle, topicPrompt });
        const res = await this._encodePacket(packetBytes, {
          key,
          handle,
          topicPrompt,
          temperature,
          topK,
          maxChars,
          originalBytes: chunk.originalBytes,
          compressed: chunk.compressed,
        });
        tweets.push(res.coverText);
        if (autoFit && res.coverText.length > maxChars) {
          oversized = true;
          break;
        }
      }

      if (!oversized || chunkBudget <= 12 || attempt === 3) {
        return {
          tweets,
          totalChunks: chunks.length,
          elapsedMs: Math.round(performance.now() - t0),
        };
      }

      chunkBudget = Math.max(12, Math.floor(chunkBudget * 0.75));
    }
  }

  /**
   * Decode and reassemble a multi-tweet Birdsong thread.
   *
   * @param {string[]} tweets
   * @param {object} opts
   */
  async decodeThread(tweets, opts = {}) {
    if (!this.loaded) await this.load();

    if (!Array.isArray(tweets) || tweets.length === 0) {
      return { ok: false, message: null, error: 'No tweets provided' };
    }

    const decodedChunks = [];
    for (let i = 0; i < tweets.length; i++) {
      const res = await this.decode(tweets[i], opts);
      if (!res.ok) {
        return {
          ok: false,
          message: null,
          error: `Chunk ${i} failed: ${res.error ?? 'decode error'}`,
        };
      }
      decodedChunks.push(res);
    }

    if (decodedChunks.length === 1 && !decodedChunks[0].threaded) {
      return { ok: true, message: decodedChunks[0].message, error: null };
    }

    const totalChunks = decodedChunks[0].totalChunks;
    const compressed = decodedChunks[0].compressed;
    if (totalChunks !== decodedChunks.length) {
      return {
        ok: false,
        message: null,
        error: `Expected ${totalChunks} thread tweets, got ${decodedChunks.length}`,
      };
    }

    const byIndex = new Array(totalChunks);
    for (const chunk of decodedChunks) {
      if (!chunk.threaded || chunk.totalChunks !== totalChunks || chunk.compressed !== compressed) {
        return { ok: false, message: null, error: 'Inconsistent thread chunk metadata' };
      }
      if (chunk.chunkIndex < 0 || chunk.chunkIndex >= totalChunks || byIndex[chunk.chunkIndex]) {
        return { ok: false, message: null, error: `Invalid or duplicate chunkIndex ${chunk.chunkIndex}` };
      }
      byIndex[chunk.chunkIndex] = chunk.chunkBytes;
    }

    let totalLen = 0;
    for (const part of byIndex) totalLen += part.length;
    const combined = new Uint8Array(totalLen);
    let offset = 0;
    for (const part of byIndex) {
      combined.set(part, offset);
      offset += part.length;
    }

    try {
      const message = unpackText(combined, compressed);
      return { ok: true, message, error: null };
    } catch (err) {
      return { ok: false, message: null, error: `Failed to unpack thread: ${err.message}` };
    }
  }

  /**
   * Try decoding coverText across a keyring (matching handle first, then remaining entries)
   * and candidate topics, extracting the LM bitstream once per topic.
   *
   * @param {string} coverText
   * @param {{
   *   handle?: string,
   *   keyring?: Array<string|{ key: string, handle?: string }>,
   *   topics?: string[],
   *   temperature?: number,
   *   topK?: number,
   * }} [opts]
   */
  async tryDecodeWithKeyring(
    coverText,
    {
      handle = '',
      keyring = [],
      topics = [DEFAULT_TOPIC],
      temperature = DEFAULT_PARAMS.temperature,
      topK = DEFAULT_PARAMS.topK,
    } = {},
  ) {
    if (!this.loaded) await this.load();
    if (!Array.isArray(keyring) || keyring.length === 0) {
      return { ok: false };
    }

    const normTargetHandle = normalizeHandle(handle);
    const matching = [];
    const others = [];
    for (const entry of keyring) {
      const entryHandle = typeof entry === 'string' ? '' : entry?.handle;
      if (normTargetHandle && normalizeHandle(entryHandle) === normTargetHandle) {
        matching.push(entry);
      } else {
        others.push(entry);
      }
    }
    const orderedKeyring = matching.concat(others);
    const topicList = Array.isArray(topics) && topics.length > 0 ? topics : [DEFAULT_TOPIC];

    for (const topic of topicList) {
      const topicPrompt = resolveTopicPrompt(topic);
      const extracted = await this._extractBitsFromCover(coverText, {
        topicPrompt,
        temperature,
        topK,
      });
      if (!extracted.ok || extracted.bits.length < 24) continue;

      for (const entry of orderedKeyring) {
        const entryKey = typeof entry === 'string' ? entry : entry?.key;
        if (!entryKey) continue;
        const entryHandle =
          typeof entry === 'object' && entry !== null && entry.handle !== undefined
            ? entry.handle
            : handle;

        const res = await this._decryptBits(extracted.bits, {
          key: entryKey,
          handle: entryHandle,
          topicPrompt,
        });
        if (res.ok) {
          return {
            ok: true,
            message: res.message,
            matchedEntry: entry,
            topic,
          };
        }
      }
    }

    return { ok: false };
  }
}
