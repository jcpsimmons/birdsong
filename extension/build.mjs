import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';
import { generateIcons } from './icons/generate-icons.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const SRC_DIR = path.join(__dirname, 'src');
const ICONS_DIR = path.join(__dirname, 'icons');
const DIST_DIR = path.join(__dirname, 'dist');
const DIST_ICONS_DIR = path.join(DIST_DIR, 'icons');
const DIST_WASM_DIR = path.join(DIST_DIR, 'wasm');

function assertNonEmptyFile(filePath, label) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing required build artifact (${label}): ${filePath}`);
  }
  const stat = fs.statSync(filePath);
  if (!stat.isFile() || stat.size === 0) {
    throw new Error(`Build artifact is empty (${label}): ${filePath}`);
  }
  return stat.size;
}

function collectOrtWasmFiles() {
  const candidateDirs = [
    path.join(ROOT_DIR, 'node_modules', '@huggingface', 'transformers', 'dist'),
    path.join(ROOT_DIR, 'node_modules', 'onnxruntime-web', 'dist'),
  ];

  const found = new Map();
  // Walk onnxruntime-web first, then @huggingface/transformers so transformers' copies take precedence if duplicated
  for (const dir of [...candidateDirs].reverse()) {
    if (!fs.existsSync(dir)) continue;
    for (const entry of fs.readdirSync(dir)) {
      if (/^ort-wasm.*\.(wasm|mjs)$/.test(entry)) {
        found.set(entry, path.join(dir, entry));
      }
    }
  }

  return found;
}

async function build() {
  // 1. Ensure icons exist in extension/icons/
  const iconFiles = ['icon16.png', 'icon48.png', 'icon128.png'];
  const missingIcon = iconFiles.some((f) => !fs.existsSync(path.join(ICONS_DIR, f)));
  if (missingIcon) {
    generateIcons(ICONS_DIR);
  }

  // 2. Reset dist/
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(DIST_ICONS_DIR, { recursive: true });
  fs.mkdirSync(DIST_WASM_DIR, { recursive: true });

  // 3. Bundle JS entrypoints via esbuild
  // background.js, content.js, and popup.js import constants/fit helpers from
  // packages/core/src/index.js but never run BirdsongEngine directly (offscreen.js does).
  // Stubbing @huggingface/transformers for those 3 keeps them tiny (~20KB) and ensures
  // background.js (MV3 service worker) never executes DOM/window checks from transformers.web.js.
  const stubTransformersPlugin = {
    name: 'stub-transformers-for-ui',
    setup(build) {
      build.onResolve({ filter: /^@huggingface\/transformers$/ }, () => ({
        path: 'transformers-stub',
        namespace: 'transformers-stub',
      }));
      build.onLoad({ filter: /.*/, namespace: 'transformers-stub' }, () => ({
        contents:
          'export const AutoModelForCausalLM = null;\n' +
          'export const AutoTokenizer = null;\n' +
          'export const Tensor = null;\n' +
          'export const env = null;\n',
        loader: 'js',
      }));
    },
  };

  const sharedEsbuild = {
    bundle: true,
    platform: 'browser',
    target: ['chrome120'],
    minify: false,
    sourcemap: false,
    logLevel: 'info',
  };

  await Promise.all([
    esbuild.build({
      ...sharedEsbuild,
      entryPoints: [path.join(SRC_DIR, 'background.js')],
      outfile: path.join(DIST_DIR, 'background.js'),
      format: 'esm',
      plugins: [stubTransformersPlugin],
    }),
    esbuild.build({
      ...sharedEsbuild,
      entryPoints: [path.join(SRC_DIR, 'offscreen.js')],
      outfile: path.join(DIST_DIR, 'offscreen.js'),
      format: 'esm',
    }),
    esbuild.build({
      ...sharedEsbuild,
      entryPoints: [path.join(SRC_DIR, 'popup.js')],
      outfile: path.join(DIST_DIR, 'popup.js'),
      format: 'esm',
      plugins: [stubTransformersPlugin],
    }),
    esbuild.build({
      ...sharedEsbuild,
      entryPoints: [path.join(SRC_DIR, 'content.js')],
      outfile: path.join(DIST_DIR, 'content.js'),
      format: 'iife',
      plugins: [stubTransformersPlugin],
    }),
  ]);

  // 4. Copy static extension files
  const staticCopies = [
    [path.join(__dirname, 'manifest.json'), path.join(DIST_DIR, 'manifest.json')],
    [path.join(SRC_DIR, 'popup.html'), path.join(DIST_DIR, 'popup.html')],
    [path.join(SRC_DIR, 'offscreen.html'), path.join(DIST_DIR, 'offscreen.html')],
  ];
  for (const [src, dst] of staticCopies) {
    fs.copyFileSync(src, dst);
  }

  // content.css runs on x.com: inline the font as a data URI so the extension
  // exposes no web_accessible_resources a page could probe to detect it.
  const fontB64 = fs.readFileSync(path.join(SRC_DIR, 'fonts', 'bbt437.woff2')).toString('base64');
  const contentCss = fs
    .readFileSync(path.join(SRC_DIR, 'content.css'), 'utf8')
    .replace(
      "url('chrome-extension://__MSG_@@extension_id__/fonts/bbt437.woff2')",
      `url('data:font/woff2;base64,${fontB64}')`
    );
  if (!contentCss.includes('data:font/woff2;base64,')) {
    throw new Error('content.css font-face url not found for inlining');
  }
  fs.writeFileSync(path.join(DIST_DIR, 'content.css'), contentCss);

  for (const icon of iconFiles) {
    fs.copyFileSync(path.join(ICONS_DIR, icon), path.join(DIST_ICONS_DIR, icon));
  }

  // 4b. Copy bundled fonts (BigBlueTerm437 subset used by popup.html and content.css)
  const srcFontsDir = path.join(SRC_DIR, 'fonts');
  const distFontsDir = path.join(DIST_DIR, 'fonts');
  fs.cpSync(srcFontsDir, distFontsDir, { recursive: true });
  assertNonEmptyFile(path.join(distFontsDir, 'bbt437.woff2'), 'fonts/bbt437.woff2');

  // 5. Copy all ort-wasm*.wasm and ort-wasm*.mjs into dist/wasm/
  const ortFiles = collectOrtWasmFiles();
  if (ortFiles.size === 0) {
    throw new Error('No ort-wasm*.wasm / ort-wasm*.mjs files found in node_modules');
  }

  let wasmCount = 0;
  let mjsCount = 0;
  for (const [filename, srcPath] of ortFiles.entries()) {
    const destPath = path.join(DIST_WASM_DIR, filename);
    fs.copyFileSync(srcPath, destPath);
    assertNonEmptyFile(destPath, `wasm/${filename}`);
    if (filename.endsWith('.wasm')) wasmCount++;
    if (filename.endsWith('.mjs')) mjsCount++;
  }

  if (wasmCount === 0 || mjsCount === 0) {
    throw new Error(
      `Expected both .wasm and .mjs ORT artifacts in dist/wasm/ (found ${wasmCount} .wasm, ${mjsCount} .mjs)`
    );
  }

  // 6. Validate all manifest-referenced artifacts exist and are non-empty
  const manifestPath = path.join(DIST_DIR, 'manifest.json');
  assertNonEmptyFile(manifestPath, 'manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

  if (manifest.background?.service_worker) {
    assertNonEmptyFile(path.join(DIST_DIR, manifest.background.service_worker), 'service_worker');
  }
  if (manifest.action?.default_popup) {
    assertNonEmptyFile(path.join(DIST_DIR, manifest.action.default_popup), 'default_popup');
  }
  for (const iconMap of [manifest.action?.default_icon, manifest.icons]) {
    if (!iconMap) continue;
    for (const [size, rel] of Object.entries(iconMap)) {
      assertNonEmptyFile(path.join(DIST_DIR, rel), `icon-${size}`);
    }
  }
  for (const cs of manifest.content_scripts || []) {
    for (const jsRel of cs.js || []) {
      assertNonEmptyFile(path.join(DIST_DIR, jsRel), `content_script:${jsRel}`);
    }
    for (const cssRel of cs.css || []) {
      assertNonEmptyFile(path.join(DIST_DIR, cssRel), `content_css:${cssRel}`);
    }
  }
  assertNonEmptyFile(path.join(DIST_DIR, 'offscreen.html'), 'offscreen.html');
  assertNonEmptyFile(path.join(DIST_DIR, 'offscreen.js'), 'offscreen.js');
  assertNonEmptyFile(path.join(DIST_DIR, 'popup.js'), 'popup.js');

  console.log(
    `Birdsong extension built cleanly -> ${DIST_DIR} (${ortFiles.size} ORT wasm/mjs artifacts)`
  );
}

build().catch((err) => {
  console.error('[birdsong build:ext] FAILED:', err);
  process.exit(1);
});
