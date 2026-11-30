import test from 'node:test';
import assert from 'node:assert/strict';
import { computeMac16, deriveKeystream, normalizeHandle } from '../src/crypto.js';
import { decodePacket, encodePacket, estimateFit, splitIntoPackets } from '../src/packet.js';
import { DEFAULT_TOPIC, TOPIC_PRESETS } from '../src/prompts.js';

test('normalizeHandle strips @, trims, and lowercases', () => {
  assert.equal(normalizeHandle('@Alice'), 'alice');
  assert.equal(normalizeHandle('  @@Bob_123  '), 'bob_123');
  assert.equal(normalizeHandle(''), '');
  assert.equal(normalizeHandle(null), '');
  assert.equal(normalizeHandle(undefined), '');
});

test('deriveKeystream is deterministic, domain-separated, and CTR-prefix consistent', async () => {
  const topic = TOPIC_PRESETS[DEFAULT_TOPIC];
  const ks100 = await deriveKeystream('secret-key', '@Alice', topic, 100);
  const ks40 = await deriveKeystream('secret-key', 'alice', topic, 40);
  assert.equal(ks100.length, 100);
  assert.equal(ks40.length, 40);
  assert.deepEqual(ks100.subarray(0, 40), ks40);

  const ksDiffKey = await deriveKeystream('other-key', '@Alice', topic, 40);
  assert.notDeepEqual(ksDiffKey, ks40);

  const ksDiffHandle = await deriveKeystream('secret-key', '@Bob', topic, 40);
  assert.notDeepEqual(ksDiffHandle, ks40);

  const ksDiffTopic = await deriveKeystream('secret-key', '@Alice', TOPIC_PRESETS.coffee, 40);
  assert.notDeepEqual(ksDiffTopic, ks40);
});

test('computeMac16 returns 2 bytes sensitive to key, handle, topic, header, and payload', async () => {
  const payload = new Uint8Array([1, 2, 3, 4]);
  const mac = await computeMac16('k', '@alice', 'topic', 0x84, payload);
  assert.equal(mac.length, 2);

  assert.deepEqual(await computeMac16('k', 'alice', 'topic', 0x84, payload), mac);
  assert.notDeepEqual(await computeMac16('k2', 'alice', 'topic', 0x84, payload), mac);
  assert.notDeepEqual(await computeMac16('k', 'bob', 'topic', 0x84, payload), mac);
  assert.notDeepEqual(await computeMac16('k', 'alice', 'topic2', 0x84, payload), mac);
  assert.notDeepEqual(await computeMac16('k', 'alice', 'topic', 0x85, payload), mac);
  assert.notDeepEqual(
    await computeMac16('k', 'alice', 'topic', 0x84, new Uint8Array([1, 2, 3, 5])),
    mac,
  );
});

test('encodePacket and decodePacket round-trip compressed and Unicode messages', async () => {
  const opts = { key: 'birdsong-test-key', handle: '@Tester', topic: 'casual' };

  for (const msg of ['Meet at 5pm near the park', 'Hi 🚀✨', '']) {
    const pkt = await encodePacket(msg, opts);
    assert.ok(pkt instanceof Uint8Array);
    assert.ok(pkt.length >= 3);

    const decoded = await decodePacket(pkt, opts);
    assert.equal(decoded.ok, true);
    assert.equal(decoded.message, msg);
    assert.equal(decoded.threaded, false);
    assert.equal(decoded.chunkIndex, 0);
    assert.equal(decoded.totalChunks, 1);
  }
});

test('decodePacket rejects wrong key, handle, topic, or tampered bytes', async () => {
  const opts = { key: 'correct-key', handle: '@alice', topic: 'tech' };
  const pkt = await encodePacket('Secret deployment at noon', opts);

  assert.equal((await decodePacket(pkt, { ...opts, key: 'wrong-key' })).ok, false);
  assert.equal((await decodePacket(pkt, { ...opts, handle: '@bob' })).ok, false);
  assert.equal((await decodePacket(pkt, { ...opts, topic: 'coffee' })).ok, false);

  for (let i = 0; i < pkt.length; i++) {
    const tampered = pkt.slice();
    tampered[i] ^= 0x01;
    const res = await decodePacket(tampered, opts);
    assert.equal(res.ok, false, `Expected tamper failure at byte ${i}`);
  }
});

test('splitIntoPackets and estimateFit handle single and threaded messages', async () => {
  const shortMsg = 'Meet at 5pm';
  const shortFit = estimateFit(shortMsg);
  assert.equal(shortFit.fitsSingle, true);
  assert.equal(shortFit.chunksNeeded, 1);

  const singleChunks = splitIntoPackets(shortMsg, 42);
  assert.equal(singleChunks.length, 1);
  assert.equal(singleChunks[0].threaded, false);

  const longMsg =
    'This is a much longer secret message that exceeds the single-tweet budget and should cleanly split into multiple threaded Birdsong chunks for reassembly.';
  const longFit = estimateFit(longMsg, 42);
  assert.equal(longFit.fitsSingle, false);
  assert.ok(longFit.chunksNeeded >= 2);

  const chunks = splitIntoPackets(longMsg, 42);
  assert.equal(chunks.length, longFit.chunksNeeded);

  const opts = { key: 'thread-key', handle: '@alice', topic: 'casual' };
  const encodedPackets = await Promise.all(chunks.map((c) => encodePacket(c, opts)));
  const decodedPackets = await Promise.all(encodedPackets.map((p) => decodePacket(p, opts)));

  for (let i = 0; i < decodedPackets.length; i++) {
    assert.equal(decodedPackets[i].ok, true);
    assert.equal(decodedPackets[i].threaded, true);
    assert.equal(decodedPackets[i].chunkIndex, i);
    assert.equal(decodedPackets[i].totalChunks, chunks.length);
  }
});
