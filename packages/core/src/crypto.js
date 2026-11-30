/**
 * WebCrypto SHA-256 keystream derivation and 16-bit MAC for Birdsong v1.
 */

const textEncoder = new TextEncoder();

/**
 * Normalize an X handle: strip leading '@', trim whitespace, lowercase.
 * Returns "" for empty / anonymous mode.
 *
 * @param {string} [handle]
 * @returns {string}
 */
export function normalizeHandle(handle) {
  if (!handle) return '';
  return String(handle).trim().replace(/^@+/, '').trim().toLowerCase();
}

/**
 * Build the domain-separated context salt: normalizeHandle(handle) + "\x00" + topicPrompt.
 *
 * @param {string} handle
 * @param {string} topicPrompt
 * @returns {Uint8Array}
 */
export function buildContextSalt(handle, topicPrompt) {
  const norm = normalizeHandle(handle);
  const saltStr = `${norm}\x00${topicPrompt}`;
  return textEncoder.encode(saltStr);
}

/**
 * Concatenate parts (Uint8Array or single byte numbers) into one Uint8Array.
 * @param {Array<Uint8Array|number>} parts
 * @returns {Uint8Array}
 */
function concatBytes(parts) {
  let total = 0;
  for (const p of parts) {
    total += typeof p === 'number' ? 1 : p.length;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    if (typeof p === 'number') {
      out[offset++] = p & 0xff;
    } else {
      out.set(p, offset);
      offset += p.length;
    }
  }
  return out;
}

/**
 * Compute SHA-256 digest via standard WebCrypto SubtleCrypto.
 * @param {Uint8Array} data
 * @returns {Promise<Uint8Array>}
 */
async function sha256(data) {
  const buf = await globalThis.crypto.subtle.digest('SHA-256', data);
  return new Uint8Array(buf);
}

/**
 * Derive nBytes of uniform keystream via SHA-256 CTR:
 *   seed = SHA-256(utf8(key) || 0x00 || utf8("ks") || 0x00 || utf8(context_salt))
 *   block[ctr] = SHA-256(seed || uint32_be(ctr))
 *
 * @param {string} key
 * @param {string} handle
 * @param {string} topicPrompt
 * @param {number} nBytes
 * @returns {Promise<Uint8Array>}
 */
export async function deriveKeystream(key, handle, topicPrompt, nBytes) {
  const keyBytes = textEncoder.encode(String(key ?? ''));
  const ksLabel = textEncoder.encode('ks');
  const saltBytes = buildContextSalt(handle, topicPrompt);
  const seed = await sha256(concatBytes([keyBytes, 0x00, ksLabel, 0x00, saltBytes]));

  const out = new Uint8Array(nBytes);
  const blockInput = new Uint8Array(36);
  blockInput.set(seed, 0);
  const view = new DataView(blockInput.buffer);

  for (let offset = 0, ctr = 0; offset < nBytes; offset += 32, ctr++) {
    view.setUint32(32, ctr, false);
    const block = await sha256(blockInput);
    const take = Math.min(32, nBytes - offset);
    out.set(block.subarray(0, take), offset);
  }
  return out;
}

/**
 * Compute the 2-byte MAC16 tag:
 *   first 2 bytes of SHA-256(utf8(key) || 0x00 || utf8("mac") || 0x00 || utf8(context_salt) || header_byte || payload_bytes)
 *
 * @param {string} key
 * @param {string} handle
 * @param {string} topicPrompt
 * @param {number} headerByte
 * @param {Uint8Array} payloadBytes
 * @returns {Promise<Uint8Array>}
 */
export async function computeMac16(key, handle, topicPrompt, headerByte, payloadBytes) {
  const keyBytes = textEncoder.encode(String(key ?? ''));
  const macLabel = textEncoder.encode('mac');
  const saltBytes = buildContextSalt(handle, topicPrompt);
  const payload = payloadBytes instanceof Uint8Array ? payloadBytes : new Uint8Array(payloadBytes);

  const digest = await sha256(
    concatBytes([keyBytes, 0x00, macLabel, 0x00, saltBytes, headerByte & 0xff, payload]),
  );
  return digest.slice(0, 2);
}
