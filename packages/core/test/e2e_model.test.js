import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BirdsongEngine,
  DEFAULT_TOPIC,
  TOPIC_PRESETS,
  formatSmolLM2Prompt,
} from '../src/index.js';

function assertValidCoverTweet(coverText, maxChars = 280) {
  assert.ok(coverText.length > 0, 'coverText should be non-empty');
  assert.ok(coverText.length <= maxChars, `coverText length ${coverText.length} > ${maxChars}: ${coverText}`);
  assert.equal(coverText, coverText.trim(), 'coverText must not have leading/trailing whitespace');
  assert.ok(!coverText.includes('  '), 'coverText must not contain double spaces');
  assert.ok(!/[#@"`<>]/.test(coverText), `coverText contains forbidden X char: ${coverText}`);
  const lower = coverText.toLowerCase();
  assert.ok(!lower.includes('http') && !lower.includes('www.'), `coverText contains URL pattern: ${coverText}`);
  for (let i = 0; i < coverText.length; i++) {
    const code = coverText.charCodeAt(i);
    assert.ok(code >= 0x20 && code <= 0x7e, `Non-printable ASCII char ${code} in: ${coverText}`);
  }
}

function tamperTweetWord(coverText) {
  const words = coverText.split(' ');
  const idx = Math.floor(words.length / 2);
  words[idx] = words[idx] === 'banana' ? 'umbrella' : 'banana';
  return words.join(' ');
}

test('e2e SmolLM2-135M-Instruct-ONNX int8 encode/decode, security rejections, threads, keyring', async () => {
  const engine = new BirdsongEngine({
    modelId: 'onnx-community/SmolLM2-135M-Instruct-ONNX',
    dtype: 'int8',
  });
  await engine.load();
  assert.equal(engine.loaded, true);
  assert.ok(engine.loadSeconds > 0);

  // Verify formatSmolLM2Prompt matches tokenizer.apply_chat_template exactly.
  const chatPrompt = engine.tokenizer.apply_chat_template(
    [
      {
        role: 'system',
        content:
          'Write one short, casual, natural-sounding post for X under 280 characters. No hashtags, no @mentions, no links, no quotes, single paragraph.',
      },
      { role: 'user', content: TOPIC_PRESETS[DEFAULT_TOPIC] },
    ],
    { tokenize: false, add_generation_prompt: true },
  );
  assert.equal(
    formatSmolLM2Prompt(DEFAULT_TOPIC, { modelId: 'onnx-community/SmolLM2-135M-Instruct-ONNX' }),
    chatPrompt,
  );

  const opts = {
    key: 'shared-birdsong-secret-135m',
    handle: '@AliceDemo',
    topic: 'casual',
  };
  const secret = 'Meet at Blue Bottle at 5pm';
  const enc = await engine.encode(secret, opts);
  console.log('[135M single]', {
    len: enc.coverText.length,
    bitsUsed: enc.bitsUsed,
    tokensUsed: enc.tokensUsed,
    bitsPerToken: enc.bitsPerToken,
    elapsedMs: enc.elapsedMs,
    coverText: enc.coverText,
  });

  assertValidCoverTweet(enc.coverText, 280);
  assert.ok(enc.bitsUsed > 0);
  assert.ok(enc.tokensUsed > 0);
  assert.ok(enc.bitsPerToken > 0);

  const dec = await engine.decode(enc.coverText, opts);
  assert.equal(dec.ok, true);
  assert.equal(dec.message, secret);
  assert.equal(dec.threaded, false);

  // Trailing whitespace tolerance (copy-paste / X normalization)
  const decTrim = await engine.decode(`  ${enc.coverText} \n `, opts);
  assert.equal(decTrim.ok, true);
  assert.equal(decTrim.message, secret);

  // Wrong key / handle / topic rejections
  const wrongKey = await engine.decode(enc.coverText, { ...opts, key: 'wrong-key' });
  assert.equal(wrongKey.ok, false);

  const wrongHandle = await engine.decode(enc.coverText, { ...opts, handle: '@BobDemo' });
  assert.equal(wrongHandle.ok, false);

  const wrongTopic = await engine.decode(enc.coverText, { ...opts, topic: 'coffee' });
  assert.equal(wrongTopic.ok, false);

  // Tampered word rejection
  const tampered = tamperTweetWord(enc.coverText);
  const tamperedRes = await engine.decode(tampered, opts);
  assert.equal(tamperedRes.ok, false);

  // Multi-tweet thread round-trip
  const longSecret =
    'Package dropped behind the red planter on Elm Street. Bring the spare key around 6pm tonight.';
  const threadEnc = await engine.encodeThread(longSecret, opts);
  console.log('[135M thread]', {
    totalChunks: threadEnc.totalChunks,
    lengths: threadEnc.tweets.map((t) => t.length),
    elapsedMs: threadEnc.elapsedMs,
  });
  assert.ok(threadEnc.totalChunks >= 2);
  for (const t of threadEnc.tweets) {
    assertValidCoverTweet(t, 280);
  }
  const threadDec = await engine.decodeThread(threadEnc.tweets, opts);
  assert.equal(threadDec.ok, true);
  assert.equal(threadDec.message, longSecret);

  // Keyring lookup
  const krHit = await engine.tryDecodeWithKeyring(enc.coverText, {
    handle: '@AliceDemo',
    keyring: [
      { handle: '@Charlie', key: 'other-key' },
      { handle: '@alicedemo', key: 'shared-birdsong-secret-135m' },
    ],
    topics: ['coffee', 'casual'],
  });
  assert.equal(krHit.ok, true);
  assert.equal(krHit.message, secret);
  assert.equal(krHit.topic, 'casual');

  const krMiss = await engine.tryDecodeWithKeyring(enc.coverText, {
    handle: '@AliceDemo',
    keyring: [{ handle: '@alicedemo', key: 'nope' }],
    topics: ['casual'],
  });
  assert.equal(krMiss.ok, false);
});

test('e2e fine-tuned drjoshcsimmons/birdsong-smollm2-360m-onnx int8 & fp32 encode/decode, unicode, wrong-key, and tamper rejections', async () => {
  for (const dtype of ['int8', 'fp32']) {
    const engine = new BirdsongEngine({
      modelId: 'drjoshcsimmons/birdsong-smollm2-360m-onnx',
      dtype,
    });
    await engine.load();
    assert.equal(engine.loaded, true);

    assert.equal(
      formatSmolLM2Prompt(DEFAULT_TOPIC),
      `<|im_start|>user\n${TOPIC_PRESETS[DEFAULT_TOPIC]}<|im_end|>\n<|im_start|>assistant\n`,
    );

    const opts = {
      key: `primary-birdsong-${dtype}`,
      handle: '@BirdsongUser',
      topic: 'coffee',
    };
    const msg = 'Meet at 5pm ☕️';
    const enc = await engine.encode(msg, opts);
    console.log(`[birdsong-360m ${dtype}]`, {
      len: enc.coverText.length,
      bitsUsed: enc.bitsUsed,
      tokensUsed: enc.tokensUsed,
      bitsPerToken: enc.bitsPerToken,
      elapsedMs: enc.elapsedMs,
      coverText: enc.coverText,
    });

    assertValidCoverTweet(enc.coverText, 280);

    const dec = await engine.decode(enc.coverText, opts);
    assert.equal(dec.ok, true);
    assert.equal(dec.message, msg);

    assert.equal((await engine.decode(enc.coverText, { ...opts, key: 'wrong-key' })).ok, false);
    assert.equal((await engine.decode(tamperTweetWord(enc.coverText), opts)).ok, false);
  }
});
