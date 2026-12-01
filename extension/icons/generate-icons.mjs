/**
 * Pure-Node PNG icon generator for Birdsong (16x16, 48x48, 128x128).
 * Theme: NeoVim `murphy` pixel art (see GRID below).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBytes = Buffer.from(type, 'ascii');
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBytes, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([len, typeBytes, data, crc]);
}

function encodePNG(width, height, rgba) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    raw[y * stride] = 0; // filter None
    rgba.copy(raw, y * stride + 1, y * width * 4, (y + 1) * width * 4);
  }

  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

// 16x16 pixel-art master in the NeoVim `murphy` palette: phosphor-green bird
// singing cyan sound into a teal-framed terminal, with a blue statusline
// (green NORMAL block, white cursor). Scaled by whole pixels so 48/128 stay crisp.
const GRID = [
  'TTTTTTTTTTTTTTTT',
  'T..............T',
  'T.......GGG..C.T',
  'T......GGMGY..CT',
  'T......GGGGYY.CT',
  'T.GG...GGGG...CT',
  'T..GG.GGGGG..C.T',
  'T...GGGGGGG....T',
  'T....GGGGGG....T',
  'T.....GGGG.....T',
  'T......Y.Y.....T',
  'T....OOOOOOOO..T',
  'T..............T',
  'BBBBBBBBBBBBBBBB',
  'BGGGBBBBBBBBBWBB',
  'TTTTTTTTTTTTTTTT',
];

const PALETTE = {
  '.': [0x00, 0x00, 0x00], // bg
  T: [0x00, 0xaf, 0xaf], // panel border teal
  G: [0x87, 0xff, 0x87], // fg green
  M: [0xff, 0x00, 0xff], // magenta
  Y: [0xff, 0xff, 0x00], // yellow
  C: [0x00, 0xff, 0xff], // cyan
  O: [0xff, 0xa7, 0x00], // comment orange
  B: [0x00, 0x00, 0x8b], // statusline blue
  W: [0xff, 0xff, 0xff], // cursor
};

function renderIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const n = GRID.length;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const ch = GRID[Math.floor((y * n) / size)][Math.floor((x * n) / size)];
      const [r, g, b] = PALETTE[ch];
      const idx = (y * size + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }
  return encodePNG(size, size, rgba);
}

export function generateIcons(outDir = __dirname) {
  fs.mkdirSync(outDir, { recursive: true });
  for (const size of [16, 48, 128]) {
    const png = renderIcon(size);
    const outPath = path.join(outDir, `icon${size}.png`);
    fs.writeFileSync(outPath, png);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  generateIcons(__dirname);
  console.log('Generated icon16.png, icon48.png, icon128.png');
}
