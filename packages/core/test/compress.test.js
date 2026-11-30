import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { build } from 'esbuild';
import { compress, decompress, packText, unpackText } from '../src/compress.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const tablePath = path.resolve(__dirname, '../src/smaz_table.json');

test('smaz_table.json has 254 entries', () => {
  const table = JSON.parse(readFileSync(tablePath, 'utf8'));
  assert.equal(Array.isArray(table), true);
  assert.equal(table.length, 254);
});

test('compress / decompress round-trips empty, short, English, and URL strings', () => {
  const enc = new TextEncoder();
  const samples = [
    '',
    'a',
    'hi',
    'meet me at the coffee shop at 5pm',
    'The quick brown fox jumps over the lazy dog and there is nothing left.',
    'http://example.com/index.html',
    '<div>hello world</div>',
  ];

  for (const s of samples) {
    const raw = enc.encode(s);
    const comp = compress(raw);
    const decomp = decompress(comp);
    assert.deepEqual(decomp, raw, `Mismatch for: ${JSON.stringify(s)}`);
  }

  // English prose should actually shrink noticeably.
  const prose = enc.encode('This is a short message about the morning coffee and the weather today.');
  assert.ok(compress(prose).length < prose.length);
});

test('compress / decompress handles UTF-8 emojis, CJK, and long >255-byte uncompressible runs', () => {
  const enc = new TextEncoder();
  const unicode = 'Meet at 5pm! ☕️🚀 日本語テスト café naïve';
  const rawUnicode = enc.encode(unicode);
  assert.deepEqual(decompress(compress(rawUnicode)), rawUnicode);

  // 600 bytes of non-ASCII values (0x80..0xFE) force multiple 255-byte literal runs.
  const uncompressible = new Uint8Array(600);
  for (let i = 0; i < uncompressible.length; i++) {
    uncompressible[i] = 0x80 + (i % 120);
  }
  const comp = compress(uncompressible);
  assert.deepEqual(decompress(comp), uncompressible);
});

test('packText chooses compressed only when strictly smaller than raw UTF-8', () => {
  const english = 'meet at the library at 3pm today';
  const packedEng = packText(english);
  assert.equal(packedEng.compressed, true);
  assert.ok(packedEng.bytes.length < packedEng.originalBytes);
  assert.equal(unpackText(packedEng.bytes, packedEng.compressed), english);

  const emoji = '🚀🔥✨';
  const packedEmoji = packText(emoji);
  assert.equal(packedEmoji.compressed, false);
  assert.equal(unpackText(packedEmoji.bytes, packedEmoji.compressed), emoji);

  const empty = '';
  const packedEmpty = packText(empty);
  assert.equal(packedEmpty.compressed, false);
  assert.equal(packedEmpty.bytes.length, 0);
  assert.equal(unpackText(packedEmpty.bytes, packedEmpty.compressed), '');
});

test('decompress rejects truncated or invalid escape codes', () => {
  assert.throws(() => decompress(new Uint8Array([254])), /Truncated/);
  assert.throws(() => decompress(new Uint8Array([255])), /Truncated/);
  assert.throws(() => decompress(new Uint8Array([255, 0])), /Invalid/);
  assert.throws(() => decompress(new Uint8Array([255, 5, 1, 2])), /Invalid/);
});

test('esbuild bundles core index.js cleanly for browser MV3 without Node built-ins', async () => {
  const entry = path.resolve(__dirname, '../src/index.js');
  const result = await build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'browser',
    external: ['@huggingface/transformers'],
  });
  assert.equal(result.errors.length, 0);
  assert.ok(result.outputFiles[0].text.length > 1000);
});
