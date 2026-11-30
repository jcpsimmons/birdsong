import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ArithDecoder,
  ArithEncoder,
  FREQ_SCALE,
  bitsToBytes,
  buildCdfFromLogits,
  bytesToBits,
  filterSafeCandidates,
} from '../src/arith.js';

function makePrng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

test('buildCdfFromLogits produces valid cumulative frequencies summing to M = 1<<20', () => {
  const cdfs = [
    buildCdfFromLogits([0], 1.10),
    buildCdfFromLogits([2.5, 1.0, -0.5, -3.0], 1.10),
    buildCdfFromLogits([1000, 999, -1000, -1000], 0.5),
    buildCdfFromLogits(new Array(64).fill(0), 1.10),
  ];

  for (const cum of cdfs) {
    assert.equal(cum[0], 0);
    assert.equal(cum[cum.length - 1], FREQ_SCALE);
    for (let i = 0; i < cum.length - 1; i++) {
      assert.ok(cum[i + 1] > cum[i], `Zero-width interval at index ${i}`);
    }
  }
});

test('ArithEncoder and ArithDecoder round-trip random bitstreams and dynamic CDFs', () => {
  const rand = makePrng(1337);

  for (let trial = 0; trial < 50; trial++) {
    const payloadLen = 8 + Math.floor(rand() * 48);
    const payload = new Uint8Array(payloadLen);
    for (let i = 0; i < payloadLen; i++) payload[i] = Math.floor(rand() * 256);

    const pad = new Uint8Array(64);
    for (let i = 0; i < pad.length; i++) pad[i] = Math.floor(rand() * 256);

    const targetBits = bytesToBits(payload);
    const stream = targetBits.concat(bytesToBits(pad));

    const encoder = new ArithEncoder(stream);
    const decoder = new ArithDecoder();
    const stepCdfs = [];
    const symbols = [];

    // Generate dynamic random CDFs per step (varying size 2..64 and skewness).
    while (encoder.emittedCount < targetBits.length) {
      const n = 2 + Math.floor(rand() * 63);
      const logits = new Float64Array(n);
      const skew = 0.2 + rand() * 4.0;
      for (let i = 0; i < n; i++) {
        logits[i] = (rand() - 0.5) * 2 * skew;
      }
      const cum = buildCdfFromLogits(logits, 1.10);
      const idx = encoder.encodeSymbol(cum);
      stepCdfs.push(cum);
      symbols.push(idx);
    }

    for (let i = 0; i < symbols.length; i++) {
      decoder.decodeSymbol(stepCdfs[i], symbols[i]);
    }

    assert.ok(decoder.bits.length >= targetBits.length);
    const recovered = bitsToBytes(decoder.bits.slice(0, targetBits.length));
    assert.deepEqual(recovered, payload, `Mismatch on trial ${trial}`);
  }
});

test('ArithEncoder / ArithDecoder stress test extreme underflow (pending counter)', () => {
  // Nearly equal 50/50 CDFs near the midpoint force long pending underflow chains.
  const payload = new Uint8Array([0x55, 0xaa, 0x7f, 0x80, 0x00, 0xff, 0x3c, 0xc3]);
  const pad = new Uint8Array(64).fill(0x5a);
  const targetBits = bytesToBits(payload);
  const stream = targetBits.concat(bytesToBits(pad));

  const encoder = new ArithEncoder(stream);
  const decoder = new ArithDecoder();
  const nearMidCdf = buildCdfFromLogits([0.0001, 0.0, -0.0001], 1.0);
  const symbols = [];

  while (encoder.emittedCount < targetBits.length) {
    symbols.push(encoder.encodeSymbol(nearMidCdf));
  }
  for (const s of symbols) {
    decoder.decodeSymbol(nearMidCdf, s);
  }

  assert.deepEqual(bitsToBytes(decoder.bits.slice(0, targetBits.length)), payload);
});

test('filterSafeCandidates enforces tie-breaking, X-safety, URL blocking, and BPE round-trip', () => {
  const vocab = {
    0: '<|endoftext|>', // special
    1: 'good',
    2: 'tieB',
    3: 'tieA',
    4: 'bad\nline',
    5: '@user',
    6: '#tag',
    7: 'quote"',
    8: 'tick`',
    9: '<tag>',
    10: ' spaceStart',
    11: 'nonAsciié',
    12: 'p://site',
    13: 'mergeMe',
    14: 'safe2',
    15: 'w.foo',
  };

  const tokenizer = {
    decode: ([id]) => vocab[id] ?? '',
    encode: (text) => {
      // Simulate BPE merge failure for token 13 ("mergeMe").
      if (text.endsWith('mergeMe')) return [99, 999];
      for (const [idStr, piece] of Object.entries(vocab)) {
        if (text === `PREFIX${piece}`) return [100, Number(idStr)];
      }
      return [100];
    },
  };

  const logits = new Float32Array(16).fill(-10);
  logits[0] = 10.0; // special -> skip
  logits[4] = 9.0; // newline -> skip
  logits[5] = 8.9; // @ -> skip
  logits[6] = 8.8; // # -> skip
  logits[7] = 8.7; // " -> skip
  logits[8] = 8.6; // ` -> skip
  logits[9] = 8.5; // < > -> skip
  logits[10] = 8.4; // leading space on empty generatedText -> skip
  logits[11] = 8.3; // non-ASCII -> skip
  logits[13] = 8.2; // BPE round-trip mismatch -> skip
  logits[2] = 5.0; // tie with id 3 -> id 2 wins tie-break (lowest tid)
  logits[3] = 5.0;
  logits[1] = 6.0;
  logits[14] = 4.0;

  const specialIds = new Set([0]);
  const cands = filterSafeCandidates(logits, [100], 'PREFIX', '', tokenizer, specialIds, 4);
  assert.deepEqual(
    cands.map((c) => c.id),
    [1, 2, 3, 14],
  );

  // Test cross-token URL blocking ("htt" + "p://site" -> "http", "ww" + "w.foo" -> "www.").
  const logitsUrl = new Float32Array(16).fill(-10);
  logitsUrl[12] = 9.0; // "p://site" -> blocked because "htt" + "p://site" contains "http"
  logitsUrl[1] = 5.0; // "good"
  const candsHttp = filterSafeCandidates(logitsUrl, [100], 'PREFIX', 'htt', tokenizer, specialIds, 4);
  assert.ok(!candsHttp.some((c) => c.id === 12));
  assert.equal(candsHttp[0].id, 1);

  const logitsWww = new Float32Array(16).fill(-10);
  logitsWww[15] = 9.0; // "w.foo" -> blocked because "ww" + "w.foo" contains "www."
  logitsWww[1] = 5.0;
  const candsWww = filterSafeCandidates(logitsWww, [100], 'PREFIX', 'ww', tokenizer, specialIds, 4);
  assert.ok(!candsWww.some((c) => c.id === 15));
  assert.equal(candsWww[0].id, 1);

  // Test double-space blocking when generatedText ends with ' '.
  const logitsSpace = new Float32Array(16).fill(-10);
  logitsSpace[10] = 9.0; // " spaceStart" -> blocked after trailing space
  logitsSpace[1] = 5.0;
  const candsSpace = filterSafeCandidates(logitsSpace, [100], 'PREFIX', 'hello ', tokenizer, specialIds, 4);
  assert.ok(!candsSpace.some((c) => c.id === 10));
  assert.equal(candsSpace[0].id, 1);
});
