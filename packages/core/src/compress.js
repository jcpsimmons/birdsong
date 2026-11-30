/**
 * Short-English Smaz-style dictionary compressor using smaz_table.json.
 *
 * Wire codes:
 * - 0..253: codebook entry from smaz_table.json
 * - 254: literal single-byte escape followed by 1 raw byte
 * - 255: literal run escape followed by 1-byte length (1..255) + N raw bytes
 */

import SMAZ_TABLE from './smaz_table.json' with { type: 'json' };

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: true });

if (!Array.isArray(SMAZ_TABLE) || SMAZ_TABLE.length !== 254) {
  throw new Error(`Expected 254 entries in smaz_table.json, got ${SMAZ_TABLE?.length}`);
}

const ENTRY_BYTES = SMAZ_TABLE.map((s) => textEncoder.encode(s));
const CODE_BY_KEY = new Map();
let MAX_ENTRY_LEN = 0;

for (let i = 0; i < ENTRY_BYTES.length; i++) {
  const bytes = ENTRY_BYTES[i];
  if (bytes.length > MAX_ENTRY_LEN) MAX_ENTRY_LEN = bytes.length;
  // Build a binary-safe string key from raw bytes for O(1) lookup.
  let key = '';
  for (let j = 0; j < bytes.length; j++) {
    key += String.fromCharCode(bytes[j]);
  }
  if (!CODE_BY_KEY.has(key)) {
    CODE_BY_KEY.set(key, i);
  }
}

/**
 * Flush buffered literal bytes into output using code 254 (len=1) or 255 (len=2..255).
 * @param {number[]} out
 * @param {number[]} verb
 */
function flushVerbatim(out, verb) {
  if (verb.length === 0) return;
  if (verb.length === 1) {
    out.push(254, verb[0]);
  } else {
    out.push(255, verb.length);
    for (let i = 0; i < verb.length; i++) {
      out.push(verb[i]);
    }
  }
  verb.length = 0;
}

/**
 * Compress a UTF-8 byte sequence using the Birdsong Smaz dictionary.
 *
 * @param {Uint8Array} utf8Bytes
 * @returns {Uint8Array}
 */
export function compress(utf8Bytes) {
  const input = utf8Bytes instanceof Uint8Array ? utf8Bytes : new Uint8Array(utf8Bytes);
  const out = [];
  const verb = [];
  let i = 0;

  while (i < input.length) {
    const maxLen = Math.min(MAX_ENTRY_LEN, input.length - i);
    let matchedCode = -1;
    let matchedLen = 0;

    // Build slice keys up to maxLen and probe longest match first.
    const prefixes = new Array(maxLen + 1);
    let acc = '';
    for (let len = 1; len <= maxLen; len++) {
      acc += String.fromCharCode(input[i + len - 1]);
      prefixes[len] = acc;
    }
    for (let len = maxLen; len >= 1; len--) {
      const code = CODE_BY_KEY.get(prefixes[len]);
      if (code !== undefined) {
        matchedCode = code;
        matchedLen = len;
        break;
      }
    }

    if (matchedCode !== -1) {
      flushVerbatim(out, verb);
      out.push(matchedCode);
      i += matchedLen;
    } else {
      verb.push(input[i]);
      if (verb.length === 255) {
        flushVerbatim(out, verb);
      }
      i += 1;
    }
  }

  flushVerbatim(out, verb);
  return new Uint8Array(out);
}

/**
 * Decompress a Smaz-compressed byte sequence back into raw UTF-8 bytes.
 *
 * @param {Uint8Array} bytes
 * @returns {Uint8Array}
 */
export function decompress(bytes) {
  const input = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const out = [];
  let i = 0;

  while (i < input.length) {
    const code = input[i++];
    if (code === 254) {
      if (i >= input.length) {
        throw new Error('Truncated Smaz literal byte escape');
      }
      out.push(input[i++]);
    } else if (code === 255) {
      if (i >= input.length) {
        throw new Error('Truncated Smaz literal run length');
      }
      const runLen = input[i++];
      if (runLen === 0 || i + runLen > input.length) {
        throw new Error(`Invalid Smaz literal run length: ${runLen}`);
      }
      for (let j = 0; j < runLen; j++) {
        out.push(input[i++]);
      }
    } else {
      const entry = ENTRY_BYTES[code];
      for (let j = 0; j < entry.length; j++) {
        out.push(entry[j]);
      }
    }
  }

  return new Uint8Array(out);
}

/**
 * Encode a string to UTF-8 and compress if smaller than raw UTF-8.
 *
 * @param {string} str
 * @returns {{ bytes: Uint8Array, compressed: boolean, originalBytes: number }}
 */
export function packText(str) {
  const utf8 = textEncoder.encode(str);
  const comp = compress(utf8);
  if (comp.length < utf8.length) {
    return { bytes: comp, compressed: true, originalBytes: utf8.length };
  }
  return { bytes: utf8, compressed: false, originalBytes: utf8.length };
}

/**
 * Unpack payload bytes back into a UTF-8 string.
 *
 * @param {Uint8Array} bytes
 * @param {boolean} isCompressed
 * @returns {string}
 */
export function unpackText(bytes, isCompressed) {
  const raw = isCompressed ? decompress(bytes) : bytes;
  return textDecoder.decode(raw);
}
