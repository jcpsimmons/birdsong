#!/usr/bin/env node
/**
 * Renders Chrome Web Store assets for Birdsong in the Murphy NeoVim style.
 *
 *   node store/make-assets.mjs                 # promo tile + marquee
 *   node store/make-assets.mjs --screenshots   # also popup screenshots (needs extension/dist)
 *   node store/make-assets.mjs --only=promo    # one asset: promo | marquee | screenshots
 *
 * Output: store/assets/*.png (24-bit PNG, no alpha, exact store sizes).
 *
 * How it works: each asset is an HTML page written to a temp dir next to the
 * BigBlueTerm437 font and the icon, served from a throwaway localhost server
 * (module scripts and fonts do not load reliably over file://), then captured
 * with headless Chrome --screenshot at the exact pixel size.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(__dirname, 'assets');
const FONT = path.join(ROOT, 'extension/src/fonts/bbt437.woff2');
const ICON = path.join(ROOT, 'extension/icons/icon128.png');
const DIST = path.join(ROOT, 'extension/dist');
const CHROME =
  process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, 'extension/manifest.json'), 'utf8'));
const VERSION = manifest.version;

// NeoVim `murphy` palette (drj-motion-styles/styles/murphy-terminal/STYLE.md)
const M = {
  bg: '#000000',
  fg: '#87ff87',
  status: '#00008b',
  yellow: '#ffff00',
  cyan: '#00ffff',
  orange: '#ffa700',
  magenta: '#ff00ff',
  red: '#ff0000',
  peach: '#ffd7af',
  teal: '#00afaf',
  cursorline: '#444444',
  tabfill: '#303030',
  white: '#ffffff',
};

// ---------------------------------------------------------------------------
// Copy. Public-facing: went through the dr-j-voice + unslop pass (see LISTING.md).
// Keep it plain ASCII: the 437 font lacks some typographic glyphs.
// ---------------------------------------------------------------------------
const COPY = {
  tagline: 'Hide an encrypted message inside an ordinary X post.',
  mechanism: 'A language model on your machine writes the post. Your encrypted bits pick every word.',
  local: '" runs locally. no servers of ours.',
  download: '" 364 MB model, fetched once from Hugging Face',
  // Real round trip from README.md (Wasm int8, birdsong-smollm2-360m-onnx).
  exampleCover:
    'Andy Green is one month away before the first game with the Steelers heading to WinNova on November 13. How do I forget the end of it all. I like my',
  exampleSecret: 'Meet at north pier 9pm!',
};

const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function baseCss(w, h) {
  return `
  @font-face { font-family: 'BBT437'; src: url('bbt437.woff2') format('woff2'); }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: ${w}px; height: ${h}px; overflow: hidden; background: ${M.bg}; }
  body { font-family: 'BBT437', monospace; color: ${M.fg}; position: relative;
         -webkit-font-smoothing: none; font-smooth: never; }
  .pix { image-rendering: pixelated; image-rendering: crisp-edges; display: block; }
  .tabline { position: absolute; left: 0; top: 0; right: 0; display: flex; align-items: center;
             background: ${M.tabfill}; white-space: nowrap; }
  .tab { padding: 0 0.6em; height: 100%; display: flex; align-items: center; }
  .tab.sel { background: ${M.bg}; color: ${M.white}; }
  .tab.off { background: ${M.cursorline}; color: ${M.fg}; margin-left: 2px; }
  .tabfill { flex: 1; }
  .rec { color: ${M.red}; padding-right: 0.6em; }
  .rec i { display: inline-block; width: 0.6em; height: 0.6em; background: ${M.red}; margin-right: 0.4em; vertical-align: 0.02em; }
  .statusline { position: absolute; left: 0; right: 0; bottom: 0; background: ${M.status}; color: ${M.white};
                display: flex; align-items: center; white-space: nowrap; }
  .mode { background: ${M.fg}; color: ${M.bg}; padding: 0 0.6em; height: 100%; display: flex; align-items: center; }
  .statusline .mid { padding: 0 0.8em; flex: 1; }
  .statusline .right { padding: 0 0.8em; }
  .panel { position: absolute; border: 2px solid ${M.teal}; }
  .panel > .title { position: absolute; top: -0.62em; left: 0.8em; background: ${M.bg}; color: ${M.magenta};
                    padding: 0 0.35em; line-height: 1; white-space: nowrap; }
  .magenta { color: ${M.magenta}; } .cyan { color: ${M.cyan}; } .orange { color: ${M.orange}; }
  .yellow { color: ${M.yellow}; } .white { color: ${M.white}; } .peach { color: ${M.peach}; }
  .red { color: ${M.red}; } .dim { opacity: 0.55; }
  .cursor { display: inline-block; width: 0.6667em; height: 1em; background: ${M.fg}; vertical-align: -0.12em; }
  `;
}

function page(w, h, css, body) {
  return `<!doctype html><html><head><meta charset="utf-8"><style>${baseCss(w, h)}${css}</style></head>
<body>${body}</body></html>`;
}

// 440x280 small promo tile -------------------------------------------------
function promoHtml() {
  const W = 440;
  const H = 280;
  const css = `
  .tabline { height: 22px; font-size: 12px; }
  .statusline { height: 20px; font-size: 12px; }
  .icon { position: absolute; left: 20px; top: 44px; width: 128px; height: 128px; }
  .head { position: absolute; left: 166px; top: 50px; font-size: 40px; line-height: 1; color: ${M.magenta}; letter-spacing: 0; }
  .sub { position: absolute; left: 168px; top: 102px; width: 268px; font-size: 15px; line-height: 1.2; color: ${M.fg}; }
  .panel.p1 { left: 14px; top: 196px; width: 412px; height: 52px; font-size: 12px; }
  .panel.p1 .body { padding: 12px 10px 0 10px; line-height: 1.35; }
  `;
  const body = `
  <div class="tabline"><span class="tab sel">1:birdsong.ext</span><span class="tab off">2:x.com</span>
    <span class="tabfill"></span><span class="rec"><i></i>PDL</span></div>
  <img class="icon pix" src="icon128.png" alt="">
  <div class="head">BIRDSONG</div>
  <div class="sub">${esc(COPY.tagline)}</div>
  <div class="panel p1"><div class="title">:checkhealth</div>
    <div class="body"><span class="cyan">OK</span> model runs locally <span class="dim">|</span> <span class="cyan">OK</span> no servers of ours<br>
    <span class="cyan">OK</span> open source, MIT <span class="dim">|</span> <span class="cyan">OK</span> keys stay in Chrome</div></div>
  <div class="statusline"><span class="mode">NORMAL</span><span class="mid">birdsong ${esc(VERSION)}</span>
    <span class="right">bbt437 | murphy</span></div>`;
  return page(W, H, css, body);
}

// Wrap text to a fixed column count (monospace grid).
function wrap(text, cols) {
  const words = text.split(/\s+/);
  const lines = [];
  let cur = '';
  for (const w of words) {
    if (!cur) cur = w;
    else if ((cur + ' ' + w).length <= cols) cur += ' ' + w;
    else {
      lines.push(cur);
      cur = w;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

// 1400x560 marquee ----------------------------------------------------------
function marqueeHtml() {
  const W = 1400;
  const H = 560;
  const coverLines = wrap(COPY.exampleCover, 38);
  const gutter = (n, cur) =>
    `<span class="${cur ? 'yellow' : 'yellow dim'}">${String(n).padStart(2, ' ')}</span> `;
  const coverHtml = coverLines
    .map((l, i) => `<div class="ln">${gutter(i + 1, false)}${esc(l)}</div>`)
    .join('') +
    `<div class="ln">${gutter(coverLines.length + 1, false)}<span class="orange">" ${COPY.exampleCover.length} chars, ${COPY.exampleSecret.length}-char secret inside</span></div>`;
  const css = `
  .tabline { height: 34px; font-size: 19px; }
  .statusline { height: 32px; font-size: 19px; }
  .icon { position: absolute; left: 56px; top: 92px; width: 256px; height: 256px; }
  .left { position: absolute; left: 352px; top: 84px; width: 462px; }
  .head { font-size: 76px; line-height: 1; color: ${M.magenta}; }
  .sub { margin-top: 26px; font-size: 24px; line-height: 1.25; color: ${M.fg}; }
  .mech { margin-top: 18px; font-size: 18px; line-height: 1.3; color: ${M.white}; }
  .cmt { margin-top: 22px; font-size: 15px; line-height: 1.45; color: ${M.orange}; }
  .panel { font-size: 17px; }
  .panel .body { padding: 18px 16px 12px 12px; line-height: 1.32; white-space: pre; }
  .panel.post { left: 846px; top: 70px; width: 510px; height: 230px; }
  .panel.dec { left: 846px; top: 336px; width: 510px; height: 124px; }
  .ln { white-space: pre; }
  .cmdline { position: absolute; left: 0; right: 0; bottom: 32px; height: 28px; font-size: 18px;
             color: ${M.white}; padding-left: 10px; display: flex; align-items: center; }
  `;
  const body = `
  <div class="tabline"><span class="tab sel">1:birdsong.ext</span><span class="tab off">2:post.txt</span>
    <span class="tab off">3:keyring</span><span class="tabfill"></span>
    <span class="rec"><i></i>PLAUSIBLE DENIABILITY LABS</span></div>
  <img class="icon pix" src="icon128.png" alt="">
  <div class="left">
    <div class="head">BIRDSONG</div>
    <div class="sub">${esc(COPY.tagline)}</div>
    <div class="mech">${esc(COPY.mechanism)}</div>
    <div class="cmt">${esc(COPY.local)}<br>${esc(COPY.download)}</div>
  </div>
  <div class="panel post"><div class="title">:e post.txt</div>
    <div class="body">${coverHtml}</div></div>
  <div class="panel dec"><div class="title">:BirdsongDecode</div>
    <div class="body"><span class="peach">key     </span> shared passphrase <span class="dim">(keyring)</span>
<span class="peach">mac16   </span> <span class="cyan">OK</span>
<span class="peach">message </span> <span class="white">${esc(COPY.exampleSecret)}</span></div></div>
  <div class="cmdline">:echo "post.txt is carrying a message"<span class="cursor" style="margin-left:4px"></span></div>
  <div class="statusline"><span class="mode">NORMAL</span><span class="mid">post.txt [RO]  ${COPY.exampleCover.length}c  W:0 E:0</span>
    <span class="right">bbt437 | murphy | 3:1 | ALL</span></div>`;
  return page(W, H, css, body);
}

// 1280x800 screenshots of the real popup -------------------------------------
// Each shot loads extension/dist/popup.html in an iframe with a stubbed
// window.chrome (fake keyring + "model ready" state) and frames it in a
// Murphy backdrop. `click` names visible button text to click before capture.
const SHOTS = [
  {
    name: 'screenshot-1-popup',
    click: null,
    fillSecret: true,
    title: 'Hide a message in a post',
    notes: [
      'Type the secret, pick a key and a vibe.',
      'The model writes a normal-looking post',
      'that carries it.',
    ],
  },
  {
    name: 'screenshot-2-keyring',
    click: 'Keyring',
    title: 'Shared keys stay in Chrome',
    notes: [
      'Passphrases live in chrome.storage.local.',
      'Decode tries every key you hold.',
    ],
  },
  {
    name: 'screenshot-3-model',
    click: 'Model',
    title: 'Local model, one download',
    notes: [
      'SmolLM2-360M fine-tune, int8, 364 MB.',
      'Fetched once from Hugging Face, then cached.',
    ],
  },
];

const CHROME_STUB = `
<script>
(() => {
  const keyring = [
    { id: 'k1', label: 'Pier crew', handle: '@example', key: 'correct horse battery staple' },
    { id: 'k2', label: 'Book club', handle: '', key: 'a much longer shared passphrase' },
  ];
  const settings = { modelId: 'drjoshcsimmons/birdsong-smollm2-360m-onnx', dtype: 'int8', device: 'wasm',
                     defaultTopic: 'Share a casual everyday thought.', customTopics: [] };
  const status = { status: 'ready', modelId: settings.modelId, dtype: 'int8', device: 'wasm',
                   progress: { status: 'ready', progress: 100 }, error: null };
  const reply = (msg) => {
    const t = msg && msg.type;
    if (t === 'ENCODE' || t === 'ENCODE_THREAD') {
      return { ok: true, result: { coverText: ${JSON.stringify(COPY.exampleCover)},
               tweets: [${JSON.stringify(COPY.exampleCover)}], bits: 208 } };
    }
    if (t && t.startsWith('DECODE') || t === 'TRY_DECODE_KEYRING') {
      return { ok: true, result: { ok: true, message: ${JSON.stringify(COPY.exampleSecret)}, keyLabel: 'Pier crew' } };
    }
    return { ok: true, settings, keyring, ...status, models: [] };
  };
  const listeners = [];
  const ev = () => ({ addListener: (f) => listeners.push(f), removeListener() {}, hasListener: () => false });
  const store = {};
  const area = {
    get: (k, cb) => { const r = typeof k === 'string' ? { [k]: store[k] } : { ...store };
                      if (cb) cb(r); return Promise.resolve(r); },
    set: (o, cb) => { Object.assign(store, o); if (cb) cb(); return Promise.resolve(); },
    remove: (k, cb) => { if (cb) cb(); return Promise.resolve(); },
  };
  window.chrome = {
    runtime: {
      id: 'birdsong-preview', lastError: undefined,
      getURL: (p) => new URL(p, location.href).href,
      getManifest: () => (${JSON.stringify({ name: manifest.name, version: manifest.version })}),
      sendMessage: (msg, cb) => { const r = reply(msg);
        if (typeof cb === 'function') { setTimeout(() => cb(r), 0); return; }
        return Promise.resolve(r); },
      onMessage: ev(), connect: () => ({ onMessage: ev(), onDisconnect: ev(), postMessage() {} }),
    },
    storage: { local: area, sync: area, session: area, onChanged: ev() },
    tabs: { query: async () => [], create: async () => ({}) },
  };
})();
</script>`;

function screenshotHtml(shot) {
  const W = 1280;
  const H = 800;
  const css = `
  .tabline { height: 30px; font-size: 17px; }
  .statusline { height: 28px; font-size: 17px; }
  .win { left: 640px; top: 58px; width: 480px; height: 690px; }
  .win iframe { position: absolute; left: 20px; top: 18px; width: 800px; height: 800px; border: 0;
                transform-origin: 0 0; background: ${M.bg}; }
  .left { position: absolute; left: 70px; top: 150px; width: 520px; }
  .icon { width: 128px; height: 128px; margin-bottom: 30px; }
  .head { font-size: 44px; color: ${M.magenta}; line-height: 1.05; }
  .notes { margin-top: 26px; font-size: 20px; line-height: 1.45; color: ${M.fg}; }
  .brand { margin-top: 30px; font-size: 16px; color: ${M.orange}; }
  `;
  const body = `
  <div class="tabline"><span class="tab sel">1:birdsong.ext</span><span class="tab off">2:x.com</span>
    <span class="tabfill"></span><span class="rec"><i></i>PLAUSIBLE DENIABILITY LABS</span></div>
  <div class="left">
    <img class="icon pix" src="icon128.png" alt="">
    <div class="head">${esc(shot.title)}</div>
    <div class="notes">${shot.notes.map(esc).join('<br>')}</div>
    <div class="brand">" pdl.wtf | github.com/jcpsimmons/birdsong</div>
  </div>
  <div class="panel win"><div class="title">:popup birdsong</div>
    <iframe id="pop" src="popup/popup.html"></iframe></div>
  <div class="statusline"><span class="mode">NORMAL</span><span class="mid">popup.html [RO]</span>
    <span class="right">bbt437 | murphy | ALL</span></div>
  <script>
    const f = document.getElementById('pop');
    // Fit the panel to whatever size the popup renders at, then scale it up
    // as far as the space right of the caption allows.
    function fit() {
      const d = f.contentDocument;
      const w = Math.max(d.body.scrollWidth, d.documentElement.scrollWidth);
      const h = Math.max(d.body.scrollHeight, d.documentElement.scrollHeight);
      const scale = Math.min(1.25, 560 / w, 680 / h);
      f.style.width = w + 'px';
      f.style.height = h + 'px';
      f.style.transform = 'scale(' + scale + ')';
      const win = f.parentElement;
      const pw = Math.round(w * scale + 40);
      const ph = Math.round(h * scale + 36);
      win.style.width = pw + 'px';
      win.style.height = ph + 'px';
      win.style.left = (1280 - 60 - pw) + 'px';
      win.style.top = Math.round(30 + (742 - ph) / 2) + 'px';
    }
    f.addEventListener('load', () => {
      // Shrink the frame first so the popup reports its natural width.
      f.style.width = '300px'; f.style.height = '300px';
      setTimeout(fit, 150);
      setTimeout(fit, 900);
      if (${JSON.stringify(Boolean(shot.fillSecret))}) {
        setTimeout(() => {
          const ta = f.contentDocument.querySelector('textarea');
          if (ta) { ta.value = ${JSON.stringify(COPY.exampleSecret)};
                    ta.dispatchEvent(new Event('input', { bubbles: true })); }
        }, 300);
      }
      const want = ${JSON.stringify(shot.click)};
      if (!want) return;
      setTimeout(() => {
        const d = f.contentDocument;
        const el = [...d.querySelectorAll('button, [role=tab], a, .tab, li')]
          .find((b) => b.textContent.trim().toLowerCase() === want.toLowerCase())
          || [...d.querySelectorAll('button, [role=tab], a, .tab, li')]
          .find((b) => b.textContent.trim().toLowerCase().includes(want.toLowerCase()));
        if (el) el.click();
      }, 300);
    });
  </script>`;
  return page(W, H, css, body);
}

// ---------------------------------------------------------------------------
function serve(dir) {
  const types = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript',
    '.mjs': 'text/javascript',
    '.css': 'text/css',
    '.png': 'image/png',
    '.woff2': 'font/woff2',
    '.json': 'application/json',
    '.wasm': 'application/wasm',
  };
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname).replace(/^\/+/, '');
    const file = path.join(dir, rel);
    if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404);
      res.end();
      return;
    }
    res.writeHead(200, { 'content-type': types[path.extname(file)] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

function capture(url, out, w, h) {
  // Chrome must run while our server's event loop is free, so use async spawn.
  return new Promise((resolve, reject) => {
    import('node:child_process').then(({ execFile }) => {
      execFile(
        CHROME,
        [
          '--headless=new',
          '--disable-gpu',
          '--hide-scrollbars',
          '--force-device-scale-factor=1',
          '--default-background-color=000000ff',
          '--run-all-compositor-stages-before-draw',
          '--virtual-time-budget=4000',
          `--user-data-dir=${fs.mkdtempSync(path.join(os.tmpdir(), 'bs-chrome-'))}`,
          `--window-size=${w},${h}`,
          `--screenshot=${out}`,
          url,
        ],
        { timeout: 60000 },
        (err) => (err && !fs.existsSync(out) ? reject(err) : resolve())
      );
    });
  });
}

// Read PNG IHDR to confirm exact store dimensions.
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), colorType: b[25] };
}

// The store rejects alpha on screenshots/promo tiles in some flows; Chrome's
// --screenshot writes RGBA. Re-encode as 24-bit RGB (pure Node, no deps).
function stripAlpha(file) {
  const b = fs.readFileSync(file);
  let off = 8;
  let w, h, bitDepth, colorType;
  const idat = [];
  while (off < b.length) {
    const len = b.readUInt32BE(off);
    const type = b.toString('ascii', off + 4, off + 8);
    const data = b.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      w = data.readUInt32BE(0);
      h = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') idat.push(data);
    off += 12 + len;
  }
  if (colorType !== 6 || bitDepth !== 8) return; // already RGB or unexpected: leave it
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const bpp = 4;
  const stride = w * bpp;
  const out = Buffer.alloc(h * (w * 3 + 1));
  let prev = Buffer.alloc(stride);
  for (let y = 0; y < h; y++) {
    const ft = raw[y * (stride + 1)];
    const line = Buffer.from(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? line[x - bpp] : 0;
      const up = prev[x];
      const c = x >= bpp ? prev[x - bpp] : 0;
      let v = line[x];
      if (ft === 1) v += a;
      else if (ft === 2) v += up;
      else if (ft === 3) v += (a + up) >> 1;
      else if (ft === 4) {
        const p = a + up - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - up);
        const pc = Math.abs(p - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? up : c;
      }
      line[x] = v & 0xff;
    }
    const o = y * (w * 3 + 1);
    out[o] = 0;
    for (let x = 0; x < w; x++) {
      out[o + 1 + x * 3] = line[x * 4];
      out[o + 2 + x * 3] = line[x * 4 + 1];
      out[o + 3 + x * 3] = line[x * 4 + 2];
    }
    prev = line;
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf) => {
    let c = 0xffffffff;
    for (const x of buf) c = crcTable[(c ^ x) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const c = Buffer.alloc(4);
    c.writeUInt32BE(crc(td));
    return Buffer.concat([len, td, c]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  fs.writeFileSync(
    file,
    Buffer.concat([
      Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
      chunk('IHDR', ihdr),
      chunk('IDAT', zlib.deflateSync(out, { level: 9 })),
      chunk('IEND', Buffer.alloc(0)),
    ])
  );
}

async function main() {
  const args = process.argv.slice(2);
  const only = (args.find((a) => a.startsWith('--only=')) || '').slice(7);
  const wantShots = args.includes('--screenshots') || only === 'screenshots';

  if (!fs.existsSync(CHROME)) throw new Error(`Chrome not found at ${CHROME} (set CHROME_BIN)`);
  fs.mkdirSync(OUT, { recursive: true });
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'birdsong-assets-'));
  fs.copyFileSync(FONT, path.join(work, 'bbt437.woff2'));
  fs.copyFileSync(ICON, path.join(work, 'icon128.png'));

  const jobs = [];
  if (!only || only === 'promo') jobs.push({ name: 'promo-small-440x280', w: 440, h: 280, html: promoHtml() });
  if (!only || only === 'marquee') jobs.push({ name: 'promo-marquee-1400x560', w: 1400, h: 560, html: marqueeHtml() });

  if (wantShots) {
    if (!fs.existsSync(path.join(DIST, 'popup.html'))) {
      throw new Error('extension/dist/popup.html missing: run `npm run build:ext` first');
    }
    const popDir = path.join(work, 'popup');
    fs.cpSync(DIST, popDir, { recursive: true, filter: (src) => !src.includes(`${path.sep}wasm`) });
    // The popup may reference the font under fonts/ once restyled; make sure it resolves.
    fs.mkdirSync(path.join(popDir, 'fonts'), { recursive: true });
    fs.copyFileSync(FONT, path.join(popDir, 'fonts', 'bbt437.woff2'));
    const popHtml = fs.readFileSync(path.join(popDir, 'popup.html'), 'utf8');
    fs.writeFileSync(
      path.join(popDir, 'popup.html'),
      popHtml.replace(/<head>/i, `<head>${CHROME_STUB}`)
    );
    for (const shot of SHOTS) {
      jobs.push({ name: shot.name, w: 1280, h: 800, html: screenshotHtml(shot) });
    }
  }

  const server = await serve(work);
  const port = server.address().port;
  try {
    for (const job of jobs) {
      const htmlName = `${job.name}.html`;
      fs.writeFileSync(path.join(work, htmlName), job.html);
      const out = path.join(OUT, `${job.name}.png`);
      fs.rmSync(out, { force: true });
      await capture(`http://127.0.0.1:${port}/${htmlName}`, out, job.w, job.h);
      stripAlpha(out);
      const s = pngSize(out);
      const ok = s.w === job.w && s.h === job.h;
      console.log(`${ok ? 'ok  ' : 'SIZE'} ${path.relative(ROOT, out)} ${s.w}x${s.h}${ok ? '' : ` (want ${job.w}x${job.h})`}`);
      if (args.includes('--keep-html')) {
        fs.copyFileSync(path.join(work, htmlName), path.join(OUT, htmlName));
      }
    }
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error('[make-assets] FAILED:', err.message || err);
  process.exit(1);
});
