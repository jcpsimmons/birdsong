/**
 * 48-bit Witten-Neal-Cleary BigInt arithmetic coder, float64 CDF builder,
 * and X-safe strict BPE round-trip candidate filter for Birdsong v1.
 */

export const FREQ_SCALE = 1 << 20; // 1,048,576
export const M_BIGINT = 1n << 20n;

export const PREC = 48;
export const FULL = 1n << 48n;
export const HALF = 1n << 47n;
export const QUARTER = 1n << 46n;
export const THREE_QUARTER = 3n << 46n;

const BLOCKED_CHARS = new Set(['@', '#', '"', '`', '<', '>']);

/**
 * Convert bytes into an MSB-first array of bits (0 | 1).
 * @param {Uint8Array} bytes
 * @returns {number[]}
 */
export function bytesToBits(bytes) {
  const bits = new Array(bytes.length * 8);
  let k = 0;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    for (let shift = 7; shift >= 0; shift--) {
      bits[k++] = (b >> shift) & 1;
    }
  }
  return bits;
}

/**
 * Convert an MSB-first bit array (length multiple of 8) into a Uint8Array.
 * @param {number[]} bits
 * @returns {Uint8Array}
 */
export function bitsToBytes(bits) {
  const byteLen = Math.floor(bits.length / 8);
  const out = new Uint8Array(byteLen);
  for (let i = 0; i < byteLen; i++) {
    let val = 0;
    const base = i * 8;
    for (let b = 0; b < 8; b++) {
      val = (val << 1) | (bits[base + b] & 1);
    }
    out[i] = val;
  }
  return out;
}

/**
 * Steganographic arithmetic encoder (WNC decoder role):
 * consumes ciphertext + padding bits and selects symbol indices from dynamic CDFs.
 */
export class ArithEncoder {
  /**
   * @param {number[]|Uint8Array} bits MSB-first bit array (ciphertext + padding bits)
   */
  constructor(bits) {
    this.bits = bits;
    this.bitIdx = 0;
    this.low = 0n;
    this.high = FULL;
    this.pending = 0;
    this.emittedCount = 0;
    this.code = 0n;

    for (let i = 0; i < PREC; i++) {
      this.code = (this.code << 1n) | this._nextBit();
    }
  }

  _nextBit() {
    if (this.bitIdx < this.bits.length) {
      return BigInt(this.bits[this.bitIdx++] & 1);
    }
    this.bitIdx++;
    return 0n;
  }

  /**
   * Select the symbol index matching the current code in [low, high) and renormalize.
   *
   * @param {Int32Array|number[]|bigint[]} cum Cumulative frequencies with cum[0] = 0, cum[n] = M
   * @returns {number} Selected candidate index
   */
  encodeSymbol(cum) {
    const n = cum.length - 1;
    const range = this.high - this.low;
    const value = ((this.code - this.low + 1n) * M_BIGINT - 1n) / range;

    // Binary search for idx where cum[idx] <= value < cum[idx + 1].
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (BigInt(cum[mid]) <= value) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const idx = lo;

    const cLow = BigInt(cum[idx]);
    const cHigh = BigInt(cum[idx + 1]);
    this.high = this.low + (range * cHigh) / M_BIGINT;
    this.low = this.low + (range * cLow) / M_BIGINT;

    for (;;) {
      if (this.high <= HALF) {
        this.emittedCount += 1 + this.pending;
        this.pending = 0;
      } else if (this.low >= HALF) {
        this.emittedCount += 1 + this.pending;
        this.pending = 0;
        this.code -= HALF;
        this.low -= HALF;
        this.high -= HALF;
      } else if (this.low >= QUARTER && this.high <= THREE_QUARTER) {
        this.pending++;
        this.code -= QUARTER;
        this.low -= QUARTER;
        this.high -= QUARTER;
      } else {
        break;
      }
      this.low <<= 1n;
      this.high <<= 1n;
      this.code = (this.code << 1n) | this._nextBit();
    }

    return idx;
  }
}

/**
 * Steganographic arithmetic decoder (WNC encoder role):
 * consumes token symbol indices and recovers the exact ciphertext bits.
 */
export class ArithDecoder {
  constructor() {
    this.low = 0n;
    this.high = FULL;
    this.pending = 0;
    this.bits = [];
  }

  _emitBit(bit) {
    this.bits.push(bit);
    const inv = bit ^ 1;
    while (this.pending > 0) {
      this.bits.push(inv);
      this.pending--;
    }
  }

  /**
   * Feed one observed symbol index with its step CDF and emit recovered bits.
   *
   * @param {Int32Array|number[]|bigint[]} cum Cumulative frequencies with cum[0] = 0, cum[n] = M
   * @param {number} idx Observed candidate index
   */
  decodeSymbol(cum, idx) {
    const range = this.high - this.low;
    const cLow = BigInt(cum[idx]);
    const cHigh = BigInt(cum[idx + 1]);
    this.high = this.low + (range * cHigh) / M_BIGINT;
    this.low = this.low + (range * cLow) / M_BIGINT;

    for (;;) {
      if (this.high <= HALF) {
        this._emitBit(0);
      } else if (this.low >= HALF) {
        this._emitBit(1);
        this.low -= HALF;
        this.high -= HALF;
      } else if (this.low >= QUARTER && this.high <= THREE_QUARTER) {
        this.pending++;
        this.low -= QUARTER;
        this.high -= QUARTER;
      } else {
        break;
      }
      this.low <<= 1n;
      this.high <<= 1n;
    }
  }
}

/**
 * Build integer cumulative frequencies (total M = 1 << 20) from candidate logits
 * using float64 temperature-scaled softmax per SPEC.md Section 2.
 *
 * @param {number[]|Float32Array|Float64Array} candLogits
 * @param {number} [temperature=1.10]
 * @returns {Int32Array}
 */
export function buildCdfFromLogits(candLogits, temperature = 1.10) {
  const n = candLogits.length;
  if (n === 0) {
    throw new Error('buildCdfFromLogits requires at least 1 candidate');
  }

  const scaled = new Float64Array(n);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = candLogits[i] / temperature;
    scaled[i] = v;
    if (v > maxVal) maxVal = v;
  }

  const exps = new Float64Array(n);
  let expSum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(scaled[i] - maxVal);
    exps[i] = e;
    expSum += e;
  }

  const avail = FREQ_SCALE - n;
  const freqs = new Int32Array(n);
  let freqSum = 0;
  for (let i = 0; i < n; i++) {
    const p = exps[i] / expSum;
    const f = 1 + Math.floor(p * avail);
    freqs[i] = f;
    freqSum += f;
  }

  let rem = FREQ_SCALE - freqSum;
  if (freqs[0] + rem >= 1) {
    freqs[0] += rem;
  } else {
    // Guard against theoretical float64 rounding overshoot where freqs[0] == 1 and rem < 0.
    let bestIdx = 0;
    for (let i = 1; i < n; i++) {
      if (freqs[i] > freqs[bestIdx]) bestIdx = i;
    }
    freqs[bestIdx] += rem;
  }

  const cum = new Int32Array(n + 1);
  cum[0] = 0;
  for (let i = 0; i < n; i++) {
    cum[i + 1] = cum[i] + freqs[i];
  }
  return cum;
}

/**
 * Return true if piece satisfies printable ASCII & X-safe character rules.
 * @param {string} piece
 * @param {string} generatedText
 * @returns {boolean}
 */
function isPieceXSafe(piece, generatedText) {
  if (!piece || piece.includes('\ufffd')) return false;
  for (let i = 0; i < piece.length; i++) {
    const code = piece.charCodeAt(i);
    if (code < 0x20 || code > 0x7e) return false;
    if (BLOCKED_CHARS.has(piece[i])) return false;
  }
  if (generatedText.length === 0 && piece.startsWith(' ')) return false;
  if (generatedText.endsWith(' ') && piece.startsWith(' ')) return false;

  const combinedLower = (generatedText + piece).toLowerCase();
  if (combinedLower.includes('http') || combinedLower.includes('www.')) return false;

  return true;
}

/**
 * Min-heap helper to select top `limit` token IDs by highest logit,
 * breaking ties deterministically by lowest token ID.
 *
 * @param {Float32Array|Float64Array|number[]} logitsData
 * @param {number} limit
 * @returns {Array<{ id: number, logit: number }>}
 */
function selectTopRawCandidates(logitsData, limit) {
  const vocabSize = logitsData.length;
  const k = Math.min(limit, vocabSize);
  const heapIds = new Int32Array(k);
  const heapVals = new Float64Array(k);
  let size = 0;

  // Min-heap comparator: returns true if a is strictly worse than b (lower logit, or higher id on tie).
  const worseThan = (valA, idA, valB, idB) => valA < valB || (valA === valB && idA > idB);

  const siftUp = (idx) => {
    while (idx > 0) {
      const parent = (idx - 1) >> 1;
      if (worseThan(heapVals[idx], heapIds[idx], heapVals[parent], heapIds[parent])) {
        const tmpId = heapIds[parent];
        const tmpVal = heapVals[parent];
        heapIds[parent] = heapIds[idx];
        heapVals[parent] = heapVals[idx];
        heapIds[idx] = tmpId;
        heapVals[idx] = tmpVal;
        idx = parent;
      } else {
        break;
      }
    }
  };

  const siftDown = (idx) => {
    for (;;) {
      let smallest = idx;
      const left = idx * 2 + 1;
      const right = left + 1;
      if (left < size && worseThan(heapVals[left], heapIds[left], heapVals[smallest], heapIds[smallest])) {
        smallest = left;
      }
      if (right < size && worseThan(heapVals[right], heapIds[right], heapVals[smallest], heapIds[smallest])) {
        smallest = right;
      }
      if (smallest === idx) break;
      const tmpId = heapIds[idx];
      const tmpVal = heapVals[idx];
      heapIds[idx] = heapIds[smallest];
      heapVals[idx] = heapVals[smallest];
      heapIds[smallest] = tmpId;
      heapVals[smallest] = tmpVal;
      idx = smallest;
    }
  };

  for (let tid = 0; tid < vocabSize; tid++) {
    const raw = logitsData[tid];
    const val = Number.isFinite(raw) ? raw : -Infinity;
    if (size < k) {
      heapIds[size] = tid;
      heapVals[size] = val;
      siftUp(size);
      size++;
    } else if (val > heapVals[0] || (val === heapVals[0] && tid < heapIds[0])) {
      heapIds[0] = tid;
      heapVals[0] = val;
      siftDown(0);
    }
  }

  const top = new Array(size);
  for (let i = 0; i < size; i++) {
    top[i] = { id: heapIds[i], logit: heapVals[i] };
  }
  top.sort((a, b) => (b.logit !== a.logit ? b.logit - a.logit : a.id - b.id));
  return top;
}

/**
 * Filter top raw LM logits to X-safe, strict BPE round-trip candidates.
 *
 * @param {Float32Array|Float64Array|number[]} logitsData
 * @param {number[]} prefixIds
 * @param {string} prefixText
 * @param {string} generatedText
 * @param {{ decode: Function, encode: Function }} tokenizer
 * @param {Set<number>|number[]} specialIds
 * @param {number} [topK=64]
 * @returns {Array<{ id: number, piece: string, logit: number }>}
 */
export function filterSafeCandidates(
  logitsData,
  prefixIds,
  prefixText,
  generatedText,
  tokenizer,
  specialIds,
  topK = 64,
) {
  const specialSet = specialIds instanceof Set ? specialIds : new Set(specialIds ?? []);
  const sortedTop = selectTopRawCandidates(logitsData, topK * 4);
  const prefixLen = prefixIds.length;
  const accepted = [];

  for (let i = 0; i < sortedTop.length; i++) {
    const { id: tid, logit } = sortedTop[i];
    if (specialSet.has(tid)) continue;

    const piece = tokenizer.decode([tid], {
      skip_special_tokens: false,
      clean_up_tokenization_spaces: false,
    });
    if (!isPieceXSafe(piece, generatedText)) continue;

    const reencoded = tokenizer.encode(prefixText + piece, { add_special_tokens: false });
    if (reencoded.length !== prefixLen + 1 || reencoded[prefixLen] !== tid) continue;

    let prefixMatches = true;
    for (let j = 0; j < prefixLen; j++) {
      if (reencoded[j] !== prefixIds[j]) {
        prefixMatches = false;
        break;
      }
    }
    if (!prefixMatches) continue;

    accepted.push({ id: tid, piece, logit });
    if (accepted.length >= topK) break;
  }

  if (accepted.length === 0) {
    for (let i = 0; i < sortedTop.length; i++) {
      const { id: tid, logit } = sortedTop[i];
      if (specialSet.has(tid)) continue;
      const piece = tokenizer.decode([tid], {
        skip_special_tokens: false,
        clean_up_tokenization_spaces: false,
      });
      accepted.push({ id: tid, piece, logit });
      break;
    }
  }

  return accepted;
}
