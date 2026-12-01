import {
  MODELS,
  TOPIC_PRESETS,
  DEFAULT_TOPIC,
  estimateFit,
  normalizeHandle,
  validateModelRepoId,
} from '../../packages/core/src/index.js';
import { attachVibeCombo, fillVibeList, rememberVibe, setVibe, vibeValue } from './vibe.js';

function sendBg(type, payload = {}) {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage({ type, payload }, (res) => {
      const err = chrome.runtime.lastError;
      if (err) {
        reject(new Error(err.message));
        return;
      }
      resolve(res || { ok: false, error: 'Empty response' });
    });
  });
}

function getModelList() {
  const raw = Array.isArray(MODELS)
    ? MODELS
    : Object.entries(MODELS || {}).map(([key, v]) =>
        typeof v === 'string' ? { id: v, label: key } : { key, ...v }
      );
  if (raw.length > 0) {
    return raw.map((m) => ({
      id: m.id || m.modelId,
      label: m.label || m.name || m.id || m.modelId,
      dtype: m.defaultDtype || m.dtype || 'int8',
      dtypes: m.dtypes || ['int8'],
    }));
  }
  return [
    {
      id: 'onnx-community/SmolLM2-360M-Instruct-ONNX',
      label: 'SmolLM2 360M Instruct (Recommended)',
      dtype: 'int8',
      dtypes: ['int8', 'q4f16'],
    },
    {
      id: 'onnx-community/SmolLM2-135M-Instruct-ONNX',
      label: 'SmolLM2 135M Instruct (Fast / Light)',
      dtype: 'int8',
      dtypes: ['int8'],
    },
  ];
}

function parseFit(msg) {
  const raw = msg || '';
  try {
    const fit = estimateFit(raw);
    if (fit && typeof fit === 'object') {
      const bytes =
        fit.packedBytes ?? fit.bestBytes ?? fit.compressedBytes ?? fit.originalBytes ?? 0;
      const maxSingle = fit.maxPayloadBytes ?? 42;
      const tweets = fit.chunksNeeded ?? (fit.fitsSingle ? 1 : Math.ceil(bytes / Math.max(1, maxSingle - 1)));
      return { bytes, maxSingle, tweets: Math.max(1, tweets), compressed: Boolean(fit.compressed) };
    }
  } catch {
    // fallback
  }
  const bytes = new TextEncoder().encode(raw).length;
  const tweets = bytes <= 42 ? 1 : Math.ceil(bytes / 41);
  return { bytes, maxSingle: 42, tweets: Math.max(1, tweets), compressed: false };
}

function generatePassphrase() {
  const bytes = new Uint8Array(18);
  crypto.getRandomValues(bytes);
  const b64 = btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');
  return `bs-${b64}`;
}

async function copyToClipboard(text, btn) {
  await navigator.clipboard.writeText(text);
  if (btn) {
    const prev = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => {
      btn.textContent = prev;
    }, 1400);
  }
}

// DOM Refs
const globalStatus = document.getElementById('global-status');
const tabBtns = document.querySelectorAll('.tab-btn');
const tabPanels = document.querySelectorAll('.tab-panel');
const subtabBtns = document.querySelectorAll('.subtab-btn');
const modeEncode = document.getElementById('mode-encode');
const modeDecode = document.getElementById('mode-decode');

// Playground Encode
const pgSecret = document.getElementById('pg-secret');
const pgFitMeta = document.getElementById('pg-fit-meta');
const pgFitFill = document.getElementById('pg-fit-fill');
const pgKeySelect = document.getElementById('pg-key-select');
const pgTopic = document.getElementById('pg-topic');
const pgPass = document.getElementById('pg-pass');
const pgHandle = document.getElementById('pg-handle');
const pgEncodeBtn = document.getElementById('pg-encode-btn');
const pgEncodeStatus = document.getElementById('pg-encode-status');
const pgEncodeOutput = document.getElementById('pg-encode-output');

// Playground Decode
const pgCoverInput = document.getElementById('pg-cover-input');
const pgDecPass = document.getElementById('pg-dec-pass');
const pgDecHandle = document.getElementById('pg-dec-handle');
const pgDecTopic = document.getElementById('pg-dec-topic');
const pgDecodeBtn = document.getElementById('pg-decode-btn');
const pgDecodeKeyringBtn = document.getElementById('pg-decode-keyring-btn');
const pgDecodeStatus = document.getElementById('pg-decode-status');
const pgDecodeOutput = document.getElementById('pg-decode-output');

// Keyring
const krFormTitle = document.getElementById('kr-form-title');
const krCancelEdit = document.getElementById('kr-cancel-edit');
const krEditId = document.getElementById('kr-edit-id');
const krLabel = document.getElementById('kr-label');
const krHandle = document.getElementById('kr-handle');
const krKey = document.getElementById('kr-key');
const krGenBtn = document.getElementById('kr-gen-btn');
const krSaveBtn = document.getElementById('kr-save-btn');
const krFormStatus = document.getElementById('kr-form-status');
const krCount = document.getElementById('kr-count');
const krList = document.getElementById('kr-list');

// Model
const mdlSelect = document.getElementById('mdl-select');
const mdlBackend = document.getElementById('mdl-backend');
const mdlTopic = document.getElementById('mdl-topic');
const mdlCustomFields = document.getElementById('mdl-custom-fields');
const mdlCustomId = document.getElementById('mdl-custom-id');
const mdlCustomDtype = document.getElementById('mdl-custom-dtype');
const mdlCustomFormat = document.getElementById('mdl-custom-format');
const mdlCustomRemove = document.getElementById('mdl-custom-remove');
const CUSTOM_OPTION = '__custom__';
const mdlSaveBtn = document.getElementById('mdl-save-btn');
const mdlPreloadBtn = document.getElementById('mdl-preload-btn');
const mdlPct = document.getElementById('mdl-pct');
const mdlProgressText = document.getElementById('mdl-progress-text');
const mdlProgressFill = document.getElementById('mdl-progress-fill');
const mdlStatusMsg = document.getElementById('mdl-status-msg');

let appState = {
  settings: null,
  keyring: [],
};

// Tab navigation
tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    tabBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
    tabPanels.forEach((p) => p.classList.toggle('is-active', p.id === `tab-${target}`));
  });
});

subtabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode;
    subtabBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
    modeEncode.classList.toggle('hidden', mode !== 'encode');
    modeDecode.classList.toggle('hidden', mode !== 'decode');
  });
});

function updateStatusUI(statusMsg) {
  if (!statusMsg) return;
  const st = statusMsg.status || 'idle';
  globalStatus.classList.remove('is-ready', 'is-loading', 'is-error');

  if (st === 'ready') {
    globalStatus.textContent = 'Model Ready';
    globalStatus.classList.add('is-ready');
    mdlPct.textContent = '100%';
    mdlProgressFill.style.width = '100%';
    mdlProgressText.textContent = `Loaded ${statusMsg.modelId} (${statusMsg.device} / ${statusMsg.dtype})`;
  } else if (st === 'loading') {
    const info = statusMsg.progressInfo || statusMsg.progress || {};
    const pct = typeof info.progress === 'number' ? Math.round(info.progress) : null;
    globalStatus.textContent = pct !== null ? `Loading ${pct}%` : 'Loading...';
    globalStatus.classList.add('is-loading');
    if (pct !== null) {
      mdlPct.textContent = `${pct}%`;
      mdlProgressFill.style.width = `${pct}%`;
    }
    const fileLabel = info.file ? ` (${info.file})` : '';
    mdlProgressText.textContent = `${info.status || 'Downloading/initializing'}${fileLabel}...`;
  } else if (st === 'error') {
    globalStatus.textContent = 'Error';
    globalStatus.classList.add('is-error');
    mdlProgressText.textContent = statusMsg.error || 'Failed to load model.';
  } else {
    globalStatus.textContent = 'Idle';
  }
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.type === 'MODEL_PROGRESS') {
    updateStatusUI(msg);
  }
});

function refreshFitMeter() {
  const fit = parseFit(pgSecret.value);
  const pct = fit.tweets === 1 ? Math.min(100, Math.round((fit.bytes / fit.maxSingle) * 100)) : 100;
  pgFitFill.style.width = `${pct}%`;
  pgFitFill.classList.toggle('is-warn', fit.tweets > 1);
  pgFitMeta.classList.toggle('is-thread', fit.tweets > 1);
  const compTag = fit.compressed ? ' (smaz)' : '';
  pgFitMeta.textContent =
    fit.tweets === 1
      ? `${fit.bytes} / ${fit.maxSingle} B${compTag} · 1 tweet`
      : `${fit.bytes} B${compTag} · ${fit.tweets}-tweet thread`;
  pgEncodeBtn.textContent = fit.tweets > 1 ? `Encode ${fit.tweets}-Tweet Thread` : 'Encode Cover Post';
}

pgSecret.addEventListener('input', refreshFitMeter);

function populateSelects() {
  const models = getModelList();
  mdlSelect.innerHTML = '';
  for (const m of models) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    mdlSelect.appendChild(opt);
  }
  for (const m of appState.settings?.customModels || []) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = `${m.label || m.id} (custom)`;
    mdlSelect.appendChild(opt);
  }
  const addOpt = document.createElement('option');
  addOpt.value = CUSTOM_OPTION;
  addOpt.textContent = 'Custom model...';
  mdlSelect.appendChild(addOpt);

  for (const input of [pgTopic, pgDecTopic, mdlTopic]) {
    attachVibeCombo(input);
  }
}

function savedCustomModel(id) {
  return (appState.settings?.customModels || []).find((m) => m.id === id);
}

/** Show the custom fields for "Custom model..." or a saved custom model. */
function syncCustomFields() {
  const v = mdlSelect.value;
  const isCustom = v === CUSTOM_OPTION || Boolean(savedCustomModel(v));
  mdlCustomFields.classList.toggle('hidden', !isCustom);
  mdlCustomRemove.classList.toggle('hidden', !savedCustomModel(v));
  const saved = savedCustomModel(v);
  if (saved) {
    mdlCustomId.value = saved.id;
    mdlCustomDtype.value = saved.dtype;
    mdlCustomFormat.value = saved.promptFormat;
  }
}

mdlSelect.addEventListener('change', syncCustomFields);

mdlCustomRemove.addEventListener('click', async () => {
  const id = mdlSelect.value;
  const list = (appState.settings?.customModels || []).filter((m) => m.id !== id);
  const res = await sendBg('SAVE_SETTINGS', { customModels: list, modelId: getModelList()[0].id });
  if (res?.ok) {
    appState.settings = res.settings;
    populateSelects();
    mdlSelect.value = res.settings.modelId;
    syncCustomFields();
    mdlStatusMsg.textContent = 'Custom model removed.';
    mdlStatusMsg.className = 'msg';
  }
});

function refreshVibeLists() {
  const custom = appState.settings?.customTopics || [];
  for (const input of [pgTopic, pgDecTopic, mdlTopic]) fillVibeList(input, custom);
}

async function rememberCustomVibe(text) {
  const prev = appState.settings?.customTopics || [];
  const next = rememberVibe(prev, text);
  if (next === prev || JSON.stringify(next) === JSON.stringify(prev)) return;
  const res = await sendBg('SAVE_SETTINGS', { customTopics: next });
  if (res?.ok) {
    appState.settings = res.settings;
    refreshVibeLists();
  }
}

function renderKeyringDropdown() {
  const prev = pgKeySelect.value;
  pgKeySelect.innerHTML = '';
  for (const entry of appState.keyring) {
    const opt = document.createElement('option');
    opt.value = entry.id;
    opt.textContent = entry.handle ? `${entry.label} (${entry.handle})` : entry.label;
    pgKeySelect.appendChild(opt);
  }
  const manual = document.createElement('option');
  manual.value = '__manual__';
  manual.textContent = 'Manual passphrase...';
  pgKeySelect.appendChild(manual);

  if (prev && [...pgKeySelect.options].some((o) => o.value === prev)) {
    pgKeySelect.value = prev;
  } else if (appState.keyring.length > 0) {
    pgKeySelect.value = appState.keyring[0].id;
  } else {
    pgKeySelect.value = '__manual__';
  }
  syncSelectedKey();
}

function syncSelectedKey() {
  if (pgKeySelect.value === '__manual__') return;
  const entry = appState.keyring.find((k) => k.id === pgKeySelect.value);
  if (entry) {
    pgPass.value = entry.key;
    pgHandle.value = entry.handle || '';
  }
}

pgKeySelect.addEventListener('change', syncSelectedKey);

function renderKeyringList() {
  krCount.textContent = `${appState.keyring.length} ${appState.keyring.length === 1 ? 'key' : 'keys'}`;
  krList.innerHTML = '';

  if (appState.keyring.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'hint';
    empty.textContent = 'No shared keys yet. Add one above to enable 1-click timeline decoding.';
    krList.appendChild(empty);
    return;
  }

  for (const entry of appState.keyring) {
    const item = document.createElement('div');
    item.className = 'key-item';

    const top = document.createElement('div');
    top.className = 'key-top';
    const title = document.createElement('span');
    title.className = 'key-title';
    title.textContent = entry.label;
    const handle = document.createElement('span');
    handle.className = 'key-handle';
    handle.textContent = entry.handle ? `@${normalizeHandle(entry.handle)}` : 'Any / Group';
    top.appendChild(title);
    top.appendChild(handle);

    const secret = document.createElement('div');
    secret.className = 'key-secret';
    secret.textContent = `${entry.key.slice(0, 6)}••••••${entry.key.slice(-3)}`;

    const actions = document.createElement('div');
    actions.className = 'btn-row';
    actions.style.marginTop = '0';

    const inviteBtn = document.createElement('button');
    inviteBtn.type = 'button';
    inviteBtn.className = 'btn btn-sm';
    inviteBtn.textContent = 'Copy Invite';
    inviteBtn.addEventListener('click', () => {
      const h = entry.handle ? `@${normalizeHandle(entry.handle)}` : '(any)';
      const snippet = `Birdsong Keyring Invite\nLabel: ${entry.label}\nHandle: ${h}\nKey: ${entry.key}`;
      copyToClipboard(snippet, inviteBtn);
    });

    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'btn btn-sm';
    editBtn.textContent = 'Edit';
    editBtn.addEventListener('click', () => {
      krEditId.value = entry.id;
      krLabel.value = entry.label;
      krHandle.value = entry.handle || '';
      krKey.value = entry.key;
      krFormTitle.textContent = 'Edit Shared Key';
      krCancelEdit.classList.remove('hidden');
      krSaveBtn.textContent = 'Update Key';
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn btn-sm btn-danger';
    delBtn.textContent = 'Delete';
    delBtn.addEventListener('click', async () => {
      const res = await sendBg('DELETE_KEY', { id: entry.id });
      if (res?.ok) {
        appState.keyring = res.keyring;
        renderKeyringList();
        renderKeyringDropdown();
      }
    });

    actions.appendChild(inviteBtn);
    actions.appendChild(editBtn);
    actions.appendChild(delBtn);

    item.appendChild(top);
    item.appendChild(secret);
    item.appendChild(actions);
    krList.appendChild(item);
  }
}

function resetKeyForm() {
  krEditId.value = '';
  krLabel.value = '';
  krHandle.value = '';
  krKey.value = '';
  krFormTitle.textContent = 'Add Shared Key';
  krCancelEdit.classList.add('hidden');
  krSaveBtn.textContent = 'Save Key';
}

krCancelEdit.addEventListener('click', resetKeyForm);
krGenBtn.addEventListener('click', () => {
  krKey.value = generatePassphrase();
});

krSaveBtn.addEventListener('click', async () => {
  const label = krLabel.value.trim();
  const handle = krHandle.value.trim();
  const key = krKey.value;
  if (!label || !key) {
    krFormStatus.textContent = 'Label and passphrase are required.';
    krFormStatus.className = 'msg is-error';
    return;
  }

  const res = await sendBg('UPSERT_KEY', {
    id: krEditId.value || undefined,
    label,
    handle,
    key,
  });
  if (res?.ok) {
    appState.keyring = res.keyring;
    resetKeyForm();
    renderKeyringList();
    renderKeyringDropdown();
    krFormStatus.textContent = 'Key saved.';
    krFormStatus.className = 'msg is-ok';
  } else {
    krFormStatus.textContent = res?.error || 'Could not save key.';
    krFormStatus.className = 'msg is-error';
  }
});

// Encode in Playground
pgEncodeBtn.addEventListener('click', async () => {
  const message = pgSecret.value;
  const key = pgPass.value;
  const handle = normalizeHandle(pgHandle.value);
  const topic = vibeValue(pgTopic);

  if (!message) {
    pgEncodeStatus.textContent = 'Enter a message to encode.';
    pgEncodeStatus.className = 'msg is-error';
    return;
  }
  if (!key) {
    pgEncodeStatus.textContent = 'Enter or select a shared passphrase.';
    pgEncodeStatus.className = 'msg is-error';
    return;
  }

  pgEncodeBtn.disabled = true;
  pgEncodeStatus.textContent = 'Encoding with local SmolLM2...';
  pgEncodeStatus.className = 'msg';
  pgEncodeOutput.innerHTML = '';

  try {
    const fit = parseFit(message);
    const type = fit.tweets > 1 ? 'ENCODE_THREAD' : 'ENCODE';
    const res = await sendBg(type, { message, key, handle, topic });
    if (!res?.ok) throw new Error(res?.error || 'Encode failed');

    const raw = res.result;
    let tweets = [];
    if (typeof raw === 'string') {
      tweets = [raw];
    } else if (Array.isArray(raw)) {
      tweets = raw.map((t) => (typeof t === 'string' ? t : t.coverText || t.text || ''));
    } else if (Array.isArray(raw?.tweets)) {
      tweets = raw.tweets.map((t) => (typeof t === 'string' ? t : t.coverText || t.text || ''));
    } else if (raw?.coverText || raw?.text) {
      tweets = [raw.coverText || raw.text];
    }
    tweets = tweets.filter(Boolean);

    pgEncodeStatus.textContent =
      tweets.length > 1 ? `Encoded into ${tweets.length} thread tweets.` : 'Encoded successfully.';
    pgEncodeStatus.className = 'msg is-ok';
    rememberCustomVibe(topic).catch(() => {});

    tweets.forEach((coverText, idx) => {
      const card = document.createElement('div');
      card.className = 'card is-accent';
      const head = document.createElement('div');
      head.className = 'card-head';
      const lbl = document.createElement('span');
      lbl.textContent =
        tweets.length > 1
          ? `Tweet ${idx + 1}/${tweets.length} · ${coverText.length}/280 chars`
          : `Cover Post · ${coverText.length}/280 chars`;
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn btn-sm';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => copyToClipboard(coverText, copyBtn));
      head.appendChild(lbl);
      head.appendChild(copyBtn);

      const body = document.createElement('div');
      body.className = 'card-body';
      body.textContent = coverText;

      card.appendChild(head);
      card.appendChild(body);
      pgEncodeOutput.appendChild(card);
    });
  } catch (err) {
    pgEncodeStatus.textContent = err.message;
    pgEncodeStatus.className = 'msg is-error';
  } finally {
    pgEncodeBtn.disabled = false;
  }
});

// Decode in Playground
function renderDecodedResult(decoded) {
  pgDecodeOutput.innerHTML = '';
  if (decoded?.ok && typeof decoded.message === 'string') {
    pgDecodeStatus.textContent = 'Authentic Birdsong message verified.';
    pgDecodeStatus.className = 'msg is-ok';

    const card = document.createElement('div');
    card.className = 'card is-accent';
    const head = document.createElement('div');
    head.className = 'card-head';
    const title = document.createElement('span');
    const matched = decoded.matchedEntry || decoded.entry;
    title.textContent = matched?.label
      ? `Decoded (${matched.label}${decoded.topic ? ` · ${decoded.topic}` : ''})`
      : 'Decoded Message';
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-sm';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', () => copyToClipboard(decoded.message, copyBtn));
    head.appendChild(title);
    head.appendChild(copyBtn);

    const body = document.createElement('div');
    body.className = 'card-body';
    body.textContent = decoded.message;

    card.appendChild(head);
    card.appendChild(body);
    pgDecodeOutput.appendChild(card);
  } else {
    pgDecodeStatus.textContent =
      decoded?.reason === 'EMPTY_KEYRING'
        ? 'Your keyring is empty. Add a key or enter a manual passphrase.'
        : 'No valid Birdsong payload found for that key/vibe.';
    pgDecodeStatus.className = 'msg is-error';
  }
}

pgDecodeBtn.addEventListener('click', async () => {
  const coverText = pgCoverInput.value.trim();
  const key = pgDecPass.value;
  const handle = normalizeHandle(pgDecHandle.value);
  const topic = vibeValue(pgDecTopic);

  if (!coverText) {
    pgDecodeStatus.textContent = 'Paste a cover post first.';
    pgDecodeStatus.className = 'msg is-error';
    return;
  }

  pgDecodeBtn.disabled = true;
  pgDecodeKeyringBtn.disabled = true;
  pgDecodeStatus.textContent = 'Decoding with local SmolLM2...';
  pgDecodeStatus.className = 'msg';
  pgDecodeOutput.innerHTML = '';

  try {
    if (!key) {
      const res = await sendBg('TRY_DECODE_KEYRING', { coverText, handle });
      if (!res?.ok) throw new Error(res?.error || 'Decode failed');
      renderDecodedResult(res.result);
    } else if (coverText.includes('\n---\n')) {
      const tweets = coverText.split('\n---\n').map((s) => s.trim()).filter(Boolean);
      const res = await sendBg('DECODE_THREAD', { tweets, key, handle, topic });
      if (!res?.ok) throw new Error(res?.error || 'Thread decode failed');
      renderDecodedResult(res.result);
      if (res.result?.ok) rememberCustomVibe(topic).catch(() => {});
    } else {
      const res = await sendBg('DECODE', { coverText, key, handle, topic });
      if (!res?.ok) throw new Error(res?.error || 'Decode failed');
      renderDecodedResult(res.result);
      if (res.result?.ok) rememberCustomVibe(topic).catch(() => {});
    }
  } catch (err) {
    pgDecodeStatus.textContent = err.message;
    pgDecodeStatus.className = 'msg is-error';
  } finally {
    pgDecodeBtn.disabled = false;
    pgDecodeKeyringBtn.disabled = false;
  }
});

pgDecodeKeyringBtn.addEventListener('click', async () => {
  const coverText = pgCoverInput.value.trim();
  const handle = normalizeHandle(pgDecHandle.value);
  if (!coverText) {
    pgDecodeStatus.textContent = 'Paste a cover post first.';
    pgDecodeStatus.className = 'msg is-error';
    return;
  }
  pgDecodeBtn.disabled = true;
  pgDecodeKeyringBtn.disabled = true;
  pgDecodeStatus.textContent = 'Trying all saved keyring entries...';
  pgDecodeStatus.className = 'msg';
  pgDecodeOutput.innerHTML = '';
  try {
    const res = await sendBg('TRY_DECODE_KEYRING', { coverText, handle });
    if (!res?.ok) throw new Error(res?.error || 'Decode failed');
    renderDecodedResult(res.result);
  } catch (err) {
    pgDecodeStatus.textContent = err.message;
    pgDecodeStatus.className = 'msg is-error';
  } finally {
    pgDecodeBtn.disabled = false;
    pgDecodeKeyringBtn.disabled = false;
  }
});

// Model Settings
function resolveBackendChoice(choice, supported) {
  if (choice === 'wasm-fp32') {
    return { device: 'wasm', dtype: supported.includes('fp32') ? 'fp32' : 'int8' };
  }
  if (choice === 'webgpu') {
    return {
      device: 'webgpu',
      dtype: supported.includes('q4f16') ? 'q4f16' : (supported.includes('fp32') ? 'fp32' : 'int8'),
    };
  }
  return { device: 'wasm', dtype: 'int8' };
}

function backendChoiceFromSettings(settings) {
  if (settings?.device === 'webgpu') return 'webgpu';
  if (settings?.dtype === 'fp32') return 'wasm-fp32';
  return 'wasm-int8';
}

async function saveModelSettings() {
  let modelId = mdlSelect.value;
  let customModels = appState.settings?.customModels || [];
  let dtype;
  let device;

  if (modelId === CUSTOM_OPTION || savedCustomModel(modelId)) {
    const check = validateModelRepoId(mdlCustomId.value);
    if (!check.ok) throw new Error(check.error);
    modelId = check.id;
    if (MODELS?.[modelId]) {
      throw new Error('That model is already in the list above. Pick it there.');
    }
    const entry = {
      id: modelId,
      dtype: mdlCustomDtype.value,
      promptFormat: mdlCustomFormat.value,
      label: modelId.split('/').pop(),
    };
    customModels = [...customModels.filter((m) => m.id !== modelId), entry];
    dtype = entry.dtype;
    device = mdlBackend.value === 'webgpu' ? 'webgpu' : 'wasm';
  } else {
    const supported = MODELS?.[modelId]?.dtypes || ['int8'];
    ({ device, dtype } = resolveBackendChoice(mdlBackend.value, supported));
  }
  const defaultTopic = vibeValue(mdlTopic);
  const customTopics = rememberVibe(appState.settings?.customTopics, defaultTopic);

  const res = await sendBg('SAVE_SETTINGS', {
    modelId,
    device,
    dtype,
    defaultTopic,
    customTopics,
    customModels,
  });
  if (res?.ok) {
    appState.settings = res.settings;
    refreshVibeLists();
    setVibe(pgTopic, defaultTopic);
    setVibe(pgDecTopic, defaultTopic);
    populateSelects();
    mdlSelect.value = res.settings.modelId;
    syncCustomFields();
    mdlStatusMsg.textContent = 'Settings saved.';
    mdlStatusMsg.className = 'msg is-ok';
    return res.settings;
  }
  throw new Error(res?.error || 'Could not save settings');
}

mdlSaveBtn.addEventListener('click', async () => {
  try {
    await saveModelSettings();
  } catch (err) {
    mdlStatusMsg.textContent = err.message;
    mdlStatusMsg.className = 'msg is-error';
  }
});

mdlPreloadBtn.addEventListener('click', async () => {
  mdlPreloadBtn.disabled = true;
  mdlStatusMsg.textContent = 'Initializing offscreen model download...';
  mdlStatusMsg.className = 'msg';
  try {
    const settings = await saveModelSettings();
    const res = await sendBg('PRELOAD', settings);
    if (!res?.ok) throw new Error(res?.error || 'Preload failed');
    updateStatusUI(res);
    mdlStatusMsg.textContent = 'Model loaded and cached locally.';
    mdlStatusMsg.className = 'msg is-ok';
  } catch (err) {
    mdlStatusMsg.textContent = err.message;
    mdlStatusMsg.className = 'msg is-error';
  } finally {
    mdlPreloadBtn.disabled = false;
  }
});

async function init() {
  populateSelects();
  refreshFitMeter();

  try {
    const stateRes = await sendBg('GET_STATE');
    if (stateRes?.ok) {
      appState.settings = stateRes.settings;
      appState.keyring = stateRes.keyring || [];

      populateSelects();
      if (appState.settings?.modelId) mdlSelect.value = appState.settings.modelId;
      syncCustomFields();
      if (appState.settings?.device || appState.settings?.dtype) {
        mdlBackend.value = backendChoiceFromSettings(appState.settings);
      }
      if (appState.settings?.defaultTopic) {
        setVibe(mdlTopic, appState.settings.defaultTopic);
        setVibe(pgTopic, appState.settings.defaultTopic);
        setVibe(pgDecTopic, appState.settings.defaultTopic);
      }
      refreshVibeLists();

      renderKeyringList();
      renderKeyringDropdown();
    }

    const statusRes = await sendBg('GET_STATUS');
    if (statusRes?.ok) {
      updateStatusUI(statusRes);
    }
  } catch (err) {
    mdlStatusMsg.textContent = `Init error: ${err.message}`;
    mdlStatusMsg.className = 'msg is-error';
  }
}

init();
