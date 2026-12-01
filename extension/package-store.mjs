#!/usr/bin/env node
/**
 * Build the extension and zip extension/dist for Chrome Web Store upload.
 *
 *   npm run package:store            # build + zip -> store/birdsong-<version>.zip
 *   node extension/package-store.mjs --no-build
 *
 * The zip has manifest.json at its root and excludes source maps and
 * .DS_Store / dotfiles. Uses the system `zip` binary (macOS and most Linux).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST = path.join(__dirname, 'dist');
const STORE = path.join(ROOT, 'store');

// Chrome Web Store hard limit on an uploaded package is 2 GB.
const STORE_LIMIT_BYTES = 2 * 1024 ** 3;

const fail = (msg) => {
  console.error(`[package:store] FAILED: ${msg}`);
  process.exit(1);
};

if (!process.argv.includes('--no-build')) {
  execFileSync(process.execPath, [path.join(__dirname, 'build.mjs')], { stdio: 'inherit' });
}

const manifestPath = path.join(DIST, 'manifest.json');
if (!fs.existsSync(manifestPath)) fail(`no manifest at ${manifestPath}`);
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

// Sanity checks the store enforces (or that would embarrass us in review).
const problems = [];
if (manifest.manifest_version !== 3) problems.push('manifest_version must be 3');
if (!/^\d+(\.\d+){0,3}$/.test(manifest.version || '')) problems.push(`bad version "${manifest.version}"`);
if (!manifest.name || manifest.name.length > 75) problems.push('name missing or over 75 chars');
if (!manifest.description || manifest.description.length > 132) {
  problems.push(`description missing or over 132 chars (${(manifest.description || '').length})`);
}
if (!manifest.icons?.['128']) problems.push('icons.128 missing');
if (problems.length) fail(problems.join('; '));

const zipName = `birdsong-${manifest.version}.zip`;
const zipPath = path.join(STORE, zipName);
fs.mkdirSync(STORE, { recursive: true });
fs.rmSync(zipPath, { force: true });

// -X: no extra file attributes, -9: max compression, -r from inside dist so
// manifest.json lands at the zip root.
execFileSync(
  'zip',
  ['-r', '-X', '-9', '-q', zipPath, '.', '-x', '*.DS_Store', '*.map', '.*', '*/.*', '__MACOSX/*'],
  { cwd: DIST, stdio: 'inherit' }
);

const listing = execFileSync('unzip', ['-Z1', zipPath], { encoding: 'utf8' })
  .split('\n')
  .filter(Boolean);
if (!listing.includes('manifest.json')) fail('manifest.json is not at the zip root');
const bad = listing.filter((f) => /\.map$|\.DS_Store$|(^|\/)\./.test(f));
if (bad.length) fail(`unwanted files in zip: ${bad.join(', ')}`);

const size = fs.statSync(zipPath).size;
if (size > STORE_LIMIT_BYTES) fail(`zip is ${size} bytes, over the store limit`);

const mb = (n) => `${(n / 1024 / 1024).toFixed(2)} MB`;
console.log(
  `[package:store] ${path.relative(ROOT, zipPath)}  ${mb(size)}  ` +
    `(${listing.filter((f) => !f.endsWith('/')).length} files)  ` +
    `${manifest.name} ${manifest.version}`
);
