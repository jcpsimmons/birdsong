/**
 * Birdsong v1 wire packet framing, MAC verification, thread splitting, and fit estimation.
 *
 * Packet layout:
 *   Byte 0:     header = (FLAG_COMPRESSED? 0x80 : 0) | (FLAG_THREADED? 0x40 : 0) | (payload_len & 0x3F)
 *   Bytes 1..2: mac16 = first 2 bytes of SHA-256(key || 0x00 || "mac" || 0x00 || context_salt || header || payload)
 *   Bytes 3..:  payload (0..63 bytes; if threaded, byte 0 is ((chunkIdx & 0x0F) << 4) | (totalChunks & 0x0F))
 */

import { packText, unpackText } from './compress.js';
import { computeMac16 } from './crypto.js';
import { resolveTopicPrompt } from './prompts.js';

export const FLAG_COMPRESSED = 0x80;
export const FLAG_THREADED = 0x40;
export const MAX_PAYLOAD_BYTES = 63;
export const DEFAULT_CHUNK_PAYLOAD_BYTES = 42;
export const MAX_THREAD_CHUNKS = 15;

/**
 * Split a message into one or more packet payload chunks ready for encodePacket().
 *
 * @param {string} message
 * @param {number} [maxPayloadBytes=42]
 * @returns {Array<{ bytes: Uint8Array, compressed: boolean, threaded: boolean, chunkIndex: number, totalChunks: number, originalBytes: number }>}
 */
export function splitIntoPackets(message, maxPayloadBytes = DEFAULT_CHUNK_PAYLOAD_BYTES) {
  if (maxPayloadBytes < 2 || maxPayloadBytes > MAX_PAYLOAD_BYTES) {
    throw new Error(`maxPayloadBytes must be between 2 and ${MAX_PAYLOAD_BYTES}`);
  }
  const { bytes, compressed, originalBytes } = packText(message);
  if (bytes.length <= maxPayloadBytes) {
    return [
      {
        bytes,
        compressed,
        threaded: false,
        chunkIndex: 0,
        totalChunks: 1,
        originalBytes,
      },
    ];
  }

  const perChunkData = maxPayloadBytes - 1; // 1 byte reserved for chunk index/total header
  const totalChunks = Math.ceil(bytes.length / perChunkData);
  if (totalChunks > MAX_THREAD_CHUNKS) {
    throw new Error(
      `Message requires ${totalChunks} thread chunks, exceeding v1 limit of ${MAX_THREAD_CHUNKS}`,
    );
  }

  const chunks = [];
  for (let idx = 0; idx < totalChunks; idx++) {
    const slice = bytes.subarray(idx * perChunkData, (idx + 1) * perChunkData);
    chunks.push({
      bytes: slice,
      compressed,
      threaded: true,
      chunkIndex: idx,
      totalChunks,
      originalBytes,
    });
  }
  return chunks;
}

/**
 * Estimate how well a message fits into single vs threaded Birdsong tweets.
 *
 * @param {string} message
 * @param {number} [maxPayloadBytes=42]
 * @returns {{
 *   originalBytes: number,
 *   packedBytes: number,
 *   compressed: boolean,
 *   packetBytes: number,
 *   bitsNeeded: number,
 *   fitsSingle: boolean,
 *   fitsWireMax: boolean,
 *   chunksNeeded: number,
 *   maxPayloadBytes: number,
 *   ratio: number,
 * }}
 */
export function estimateFit(message, maxPayloadBytes = DEFAULT_CHUNK_PAYLOAD_BYTES) {
  const { bytes, compressed, originalBytes } = packText(message);
  const packedBytes = bytes.length;
  const fitsSingle = packedBytes <= maxPayloadBytes;
  const fitsWireMax = packedBytes <= MAX_PAYLOAD_BYTES;
  const perChunkData = Math.max(1, maxPayloadBytes - 1);
  const chunksNeeded = fitsSingle ? 1 : Math.ceil(packedBytes / perChunkData);
  const packetBytes = 3 + packedBytes;
  return {
    originalBytes,
    packedBytes,
    compressed,
    packetBytes,
    bitsNeeded: packetBytes * 8,
    fitsSingle,
    fitsWireMax,
    chunksNeeded,
    maxPayloadBytes,
    ratio: originalBytes > 0 ? packedBytes / originalBytes : 1,
  };
}

/**
 * Encode a plaintext message (string) or pre-split chunk object into a Birdsong wire packet.
 *
 * @param {string|{ bytes: Uint8Array, compressed: boolean, threaded?: boolean, chunkIndex?: number, totalChunks?: number }} messageOrChunk
 * @param {{ key: string, handle?: string, topic?: string, topicPrompt?: string, threaded?: boolean, chunkIndex?: number, totalChunks?: number }} opts
 * @returns {Promise<Uint8Array>}
 */
export async function encodePacket(messageOrChunk, opts = {}) {
  const key = opts.key ?? '';
  const handle = opts.handle ?? '';
  const topicPrompt = opts.topicPrompt ?? resolveTopicPrompt(opts.topic);

  let dataBytes;
  let compressed;
  let threaded;
  let chunkIndex;
  let totalChunks;

  if (typeof messageOrChunk === 'string') {
    const packed = packText(messageOrChunk);
    dataBytes = packed.bytes;
    compressed = packed.compressed;
    threaded = Boolean(opts.threaded);
    chunkIndex = opts.chunkIndex ?? 0;
    totalChunks = opts.totalChunks ?? 1;
  } else if (messageOrChunk instanceof Uint8Array) {
    dataBytes = messageOrChunk;
    compressed = Boolean(opts.compressed);
    threaded = Boolean(opts.threaded);
    chunkIndex = opts.chunkIndex ?? 0;
    totalChunks = opts.totalChunks ?? 1;
  } else if (messageOrChunk && messageOrChunk.bytes instanceof Uint8Array) {
    dataBytes = messageOrChunk.bytes;
    compressed = Boolean(messageOrChunk.compressed);
    threaded = messageOrChunk.threaded ?? Boolean(opts.threaded);
    chunkIndex = messageOrChunk.chunkIndex ?? opts.chunkIndex ?? 0;
    totalChunks = messageOrChunk.totalChunks ?? opts.totalChunks ?? 1;
  } else {
    throw new TypeError('encodePacket expects a string, Uint8Array, or chunk descriptor');
  }

  let payloadBytes;
  if (threaded) {
    if (totalChunks < 1 || totalChunks > MAX_THREAD_CHUNKS || chunkIndex < 0 || chunkIndex >= totalChunks) {
      throw new Error(`Invalid thread chunk metadata: ${chunkIndex}/${totalChunks}`);
    }
    payloadBytes = new Uint8Array(1 + dataBytes.length);
    payloadBytes[0] = ((chunkIndex & 0x0f) << 4) | (totalChunks & 0x0f);
    payloadBytes.set(dataBytes, 1);
  } else {
    payloadBytes = dataBytes;
  }

  if (payloadBytes.length > MAX_PAYLOAD_BYTES) {
    throw new Error(
      `Payload length ${payloadBytes.length} exceeds maximum single-tweet packet capacity (${MAX_PAYLOAD_BYTES} bytes)`,
    );
  }

  const headerByte =
    (compressed ? FLAG_COMPRESSED : 0) |
    (threaded ? FLAG_THREADED : 0) |
    (payloadBytes.length & 0x3f);

  const mac16 = await computeMac16(key, handle, topicPrompt, headerByte, payloadBytes);
  const packet = new Uint8Array(3 + payloadBytes.length);
  packet[0] = headerByte;
  packet[1] = mac16[0];
  packet[2] = mac16[1];
  packet.set(payloadBytes, 3);
  return packet;
}

/**
 * Decode and authenticate a plaintext Birdsong wire packet.
 *
 * @param {Uint8Array} packetBytes
 * @param {{ key: string, handle?: string, topic?: string, topicPrompt?: string }} opts
 * @returns {Promise<{
 *   ok: boolean,
 *   message: string|null,
 *   compressed: boolean,
 *   threaded: boolean,
 *   chunkIndex: number,
 *   totalChunks: number,
 *   chunkBytes?: Uint8Array,
 *   payloadBytes?: Uint8Array,
 *   error?: string,
 * }>}
 */
export async function decodePacket(packetBytes, opts = {}) {
  const pkt = packetBytes instanceof Uint8Array ? packetBytes : new Uint8Array(packetBytes);
  if (pkt.length < 3) {
    return {
      ok: false,
      message: null,
      compressed: false,
      threaded: false,
      chunkIndex: 0,
      totalChunks: 1,
      error: 'Packet too short (< 3 bytes)',
    };
  }

  const headerByte = pkt[0];
  const compressed = Boolean(headerByte & FLAG_COMPRESSED);
  const threaded = Boolean(headerByte & FLAG_THREADED);
  const payloadLen = headerByte & 0x3f;

  if (pkt.length < 3 + payloadLen) {
    return {
      ok: false,
      message: null,
      compressed,
      threaded,
      chunkIndex: 0,
      totalChunks: 1,
      error: `Truncated packet: expected ${3 + payloadLen} bytes, got ${pkt.length}`,
    };
  }

  const key = opts.key ?? '';
  const handle = opts.handle ?? '';
  const topicPrompt = opts.topicPrompt ?? resolveTopicPrompt(opts.topic);
  const payloadBytes = pkt.subarray(3, 3 + payloadLen);

  const expectedMac = await computeMac16(key, handle, topicPrompt, headerByte, payloadBytes);
  if (pkt[1] !== expectedMac[0] || pkt[2] !== expectedMac[1]) {
    return {
      ok: false,
      message: null,
      compressed,
      threaded,
      chunkIndex: 0,
      totalChunks: 1,
      error: 'MAC verification failed',
    };
  }

  if (threaded) {
    if (payloadLen < 1) {
      return {
        ok: false,
        message: null,
        compressed,
        threaded: true,
        chunkIndex: 0,
        totalChunks: 1,
        error: 'Threaded packet missing chunk header',
      };
    }
    const meta = payloadBytes[0];
    const chunkIndex = (meta >> 4) & 0x0f;
    const totalChunks = meta & 0x0f;
    const chunkBytes = payloadBytes.subarray(1);
    let partialMsg = null;
    try {
      partialMsg = unpackText(chunkBytes, compressed);
    } catch {
      // Partial chunk of a compressed/multi-byte stream cannot always unpack standalone.
      partialMsg = null;
    }
    return {
      ok: true,
      message: partialMsg,
      compressed,
      threaded: true,
      chunkIndex,
      totalChunks,
      chunkBytes,
      payloadBytes,
    };
  }

  try {
    const message = unpackText(payloadBytes, compressed);
    return {
      ok: true,
      message,
      compressed,
      threaded: false,
      chunkIndex: 0,
      totalChunks: 1,
      chunkBytes: payloadBytes,
      payloadBytes,
    };
  } catch (err) {
    return {
      ok: false,
      message: null,
      compressed,
      threaded: false,
      chunkIndex: 0,
      totalChunks: 1,
      error: `Payload unpack failed: ${err.message}`,
    };
  }
}
