/**
 * Pure-Node PNG icon generator for Birdsong (16x16, 48x48, 128x128).
 * Theme: #0b0f17 rounded dark backdrop with #38bdf8 bird + acoustic waveform.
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

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function sdRoundedBox(px, py, bx, by, r) {
  const qx = Math.abs(px) - bx + r;
  const qy = Math.abs(py) - by + r;
  const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  const inn = Math.min(Math.max(qx, qy), 0);
  return out + inn - r;
}

function sdSegment(px, py, ax, ay, bx, by) {
  const pax = px - ax;
  const pay = py - ay;
  const bax = bx - ax;
  const bay = by - ay;
  const denom = bax * bax + bay * bay || 1;
  const h = Math.max(0, Math.min(1, (pax * bax + pay * bay) / denom));
  return Math.hypot(pax - bax * h, pay - bay * h);
}

function blendPixel(buf, idx, r, g, b, a) {
  const alpha = Math.max(0, Math.min(1, a));
  const inv = 1 - alpha;
  buf[idx] = Math.round(buf[idx] * inv + r * alpha);
  buf[idx + 1] = Math.round(buf[idx + 1] * inv + g * alpha);
  buf[idx + 2] = Math.round(buf[idx + 2] * inv + b * alpha);
  buf[idx + 3] = Math.round(Math.min(255, buf[idx + 3] + alpha * (255 - buf[idx + 3])));
}

/**
 * Render a Birdsong icon at the given pixel size.
 * Supersampled 4x for crisp anti-aliased edges even at 16x16.
 */
function renderIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const ss = 4;
  const invS = 1 / size;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let accR = 0;
      let accG = 0;
      let accB = 0;
      let accA = 0;

      for (let sy = 0; sy < ss; sy++) {
        for (let sx = 0; sx < ss; sx++) {
          // Normalized coords in [-1, 1]
          const nx = ((x + (sx + 0.5) / ss) * invS) * 2 - 1;
          const ny = ((y + (sy + 0.5) / ss) * invS) * 2 - 1;

          // Rounded square tile
          const dBox = sdRoundedBox(nx, ny, 0.92, 0.92, 0.36);
          if (dBox > 0.02) continue;
          const bgAlpha = 1 - smoothstep(-0.02, 0.02, dBox);

          // Base dark navy #0b0f17 with subtle top radial glow
          const glow = Math.max(0, 1 - Math.hypot(nx, ny + 0.35) * 0.9) * 0.14;
          let r = 11 + glow * 56;
          let g = 15 + glow * 130;
          let b = 23 + glow * 180;

          // Subtle border ring
          const borderDist = Math.abs(dBox + 0.03);
          if (borderDist < 0.035) {
            const ba = (1 - borderDist / 0.035) * 0.45;
            r = r * (1 - ba) + 56 * ba;
            g = g * (1 - ba) + 189 * ba;
            b = b * (1 - ba) + 248 * ba;
          }

          // Stylized bird / wing silhouette on left-center + acoustic wave arcs on right
          // Bird body / swooping wing (2 overlapping smooth strokes + head dot + beak)
          const dWing1 = sdSegment(nx, ny, -0.52, 0.16, -0.02, -0.34) - 0.085;
          const dWing2 = sdSegment(nx, ny, -0.42, 0.34, 0.10, -0.06) - 0.085;
          const dBody = sdSegment(nx, ny, -0.26, 0.24, 0.08, 0.06) - 0.105;
          const dHead = Math.hypot(nx - 0.09, ny + 0.10) - 0.125;
          const dBeak = sdSegment(nx, ny, 0.16, -0.11, 0.32, -0.14) - 0.042;
          const dTail = sdSegment(nx, ny, -0.28, 0.25, -0.56, 0.38) - 0.05;

          const dBird = Math.min(dWing1, dWing2, dBody, dHead, dBeak, dTail);

          // 3 waveform bars / acoustic arcs on the right side
          const w1 = sdSegment(nx, ny, 0.38, -0.02, 0.38, 0.22) - 0.048;
          const w2 = sdSegment(nx, ny, 0.54, -0.16, 0.54, 0.30) - 0.048;
          const w3 = sdSegment(nx, ny, 0.70, -0.05, 0.70, 0.20) - 0.048;
          const dWaves = Math.min(w1, w2, w3);

          const fgDist = Math.min(dBird, dWaves);
          if (fgDist < 0.03) {
            const fgAlpha = 1 - smoothstep(-0.025, 0.025, fgDist);
            // #38bdf8 -> #7dd3fc slight vertical highlight
            const hi = Math.max(0, Math.min(1, (-ny + 0.4) * 0.8));
            const fr = 56 + hi * 69;
            const fg = 189 + hi * 22;
            const fb = 248 + hi * 4;
            r = r * (1 - fgAlpha) + fr * fgAlpha;
            g = g * (1 - fgAlpha) + fg * fgAlpha;
            b = b * (1 - fgAlpha) + fb * fgAlpha;
          }

          accR += r * bgAlpha;
          accG += g * bgAlpha;
          accB += b * bgAlpha;
          accA += bgAlpha;
        }
      }

      const samples = ss * ss;
      const idx = (y * size + x) * 4;
      if (accA > 0) {
        rgba[idx] = Math.round(Math.min(255, accR / accA));
        rgba[idx + 1] = Math.round(Math.min(255, accG / accA));
        rgba[idx + 2] = Math.round(Math.min(255, accB / accA));
        rgba[idx + 3] = Math.round(Math.min(255, (accA / samples) * 255));
      }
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
