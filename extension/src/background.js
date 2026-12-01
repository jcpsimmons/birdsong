import {
  MODELS,
  DEFAULT_TOPIC,
  TOPIC_PRESETS,
  PROMPT_FORMATS,
  CUSTOM_DTYPES,
  validateModelRepoId,
} from '../../packages/core/src/index.js';

const OFFSCREEN_PATH = 'offscreen.html';
const STORAGE_KEYS = {
  KEYRING: 'birdsong_keyring',
  SETTINGS: 'birdsong_settings',
};

function resolveDefaultSettings() {
  const list = Array.isArray(MODELS) ? MODELS : Object.values(MODELS || {});
  const primary = list[0];
  return {
    modelId: primary?.id || primary?.modelId || 'drjoshcsimmons/birdsong-smollm2-360m-onnx',
    dtype: primary?.defaultDtype || primary?.dtype || 'int8',
    device: primary?.device || 'wasm',
    defaultTopic: DEFAULT_TOPIC || 'casual',
  };
}

const DEFAULT_SETTINGS = resolveDefaultSettings();

let creatingOffscreenPromise = null;

async function ensureOffscreenDocument() {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);

  if (typeof chrome.runtime.getContexts === 'function') {
    const existing = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [offscreenUrl],
    });
    if (existing.length > 0) return;
  }

  if (creatingOffscreenPromise) {
    return creatingOffscreenPromise;
  }

  creatingOffscreenPromise = (async () => {
    try {
      await chrome.offscreen.createDocument({
        url: OFFSCREEN_PATH,
        reasons: ['WORKERS'],
        justification: 'Run local ONNX SmolLM2 inference for Birdsong steganography',
      });
    } catch (err) {
      // Handle race where document was already created
      const message = err?.message || '';
      if (!message.includes('Only a single offscreen document')) {
        throw err;
      }
    } finally {
      creatingOffscreenPromise = null;
    }
  })();

  return creatingOffscreenPromise;
}

async function sendToOffscreen(type, payload = {}) {
  await ensureOffscreenDocument();
  return chrome.runtime.sendMessage({
    target: 'offscreen',
    type,
    payload,
  });
}

async function getSettings() {
  const data = await chrome.storage.local.get(STORAGE_KEYS.SETTINGS);
  return {
    ...DEFAULT_SETTINGS,
    ...(data[STORAGE_KEYS.SETTINGS] || {}),
  };
}

function cleanCustomModels(list) {
  const out = [];
  const seen = new Set();
  for (const m of Array.isArray(list) ? list : []) {
    const check = validateModelRepoId(m?.id);
    if (!check.ok || MODELS?.[check.id] || seen.has(check.id)) continue;
    seen.add(check.id);
    out.push({
      id: check.id,
      dtype: CUSTOM_DTYPES.includes(m.dtype) ? m.dtype : 'int8',
      promptFormat: Object.hasOwn(PROMPT_FORMATS, m.promptFormat) ? m.promptFormat : 'chatml-user',
      label: String(m.label || check.id).trim().slice(0, 80) || check.id,
    });
  }
  return out.slice(0, 12);
}

/** Settings fields that describe the active model, resolved for built-in or custom. */
function activeModelFields(settings) {
  const custom = (settings.customModels || []).find((m) => m.id === settings.modelId);
  return {
    modelId: settings.modelId,
    dtype: settings.dtype,
    device: settings.device,
    ...(custom ? { promptFormat: custom.promptFormat } : {}),
  };
}

async function saveSettings(partial) {
  const current = await getSettings();
  const next = { ...current, ...partial };
  if (partial.customModels !== undefined) next.customModels = cleanCustomModels(partial.customModels);
  const custom = (next.customModels || []).find((m) => m.id === next.modelId);
  const modelMeta = MODELS?.[next.modelId];
  if (custom) {
    if (!partial.dtype) next.dtype = custom.dtype;
    if (!CUSTOM_DTYPES.includes(next.dtype)) next.dtype = custom.dtype;
  } else {
    if (!modelMeta) {
      // Unknown id that is not a saved custom model: fall back to the default model.
      next.modelId = DEFAULT_SETTINGS.modelId;
    }
    const meta = MODELS?.[next.modelId];
    const supported = meta?.dtypes || ['int8'];
    if ((partial.device || partial.modelId) && !partial.dtype) {
      next.dtype =
        next.device === 'webgpu' && supported.includes('q4f16')
          ? 'q4f16'
          : meta?.defaultDtype || 'int8';
    }
    if (!supported.includes(next.dtype)) {
      next.dtype = meta?.defaultDtype || 'int8';
    }
  }
  await chrome.storage.local.set({ [STORAGE_KEYS.SETTINGS]: next });
  return next;
}

function modelPayload(settings, payload = {}) {
  const base = activeModelFields(settings);
  const modelId = payload.modelId || base.modelId;
  const custom = (settings.customModels || []).find((m) => m.id === modelId);
  return {
    modelId,
    dtype: payload.dtype || base.dtype,
    device: payload.device || base.device,
    ...(custom ? { promptFormat: payload.promptFormat || custom.promptFormat } : {}),
  };
}

async function getKeyring() {
  const data = await chrome.storage.local.get(STORAGE_KEYS.KEYRING);
  const list = data[STORAGE_KEYS.KEYRING];
  return Array.isArray(list) ? list : [];
}

async function saveKeyring(entries) {
  const clean = (Array.isArray(entries) ? entries : []).map((entry) => ({
    id: entry.id || crypto.randomUUID(),
    label: String(entry.label || '').trim() || 'Shared Key',
    handle: String(entry.handle || '').trim(),
    key: String(entry.key || ''),
  }));
  await chrome.storage.local.set({ [STORAGE_KEYS.KEYRING]: clean });
  return clean;
}

async function handleMessage(msg) {
  const { type, payload = {} } = msg;

  switch (type) {
    case 'GET_STATE': {
      const [settings, keyring] = await Promise.all([getSettings(), getKeyring()]);
      return { ok: true, settings, keyring };
    }

    case 'GET_SETTINGS': {
      const settings = await getSettings();
      return { ok: true, settings };
    }

    case 'SAVE_SETTINGS': {
      const settings = await saveSettings(payload);
      return { ok: true, settings };
    }

    case 'GET_KEYRING': {
      const keyring = await getKeyring();
      return { ok: true, keyring };
    }

    case 'SAVE_KEYRING': {
      const keyring = await saveKeyring(payload.keyring ?? payload);
      return { ok: true, keyring };
    }

    case 'UPSERT_KEY': {
      const keyring = await getKeyring();
      const id = payload.id || crypto.randomUUID();
      const entry = {
        id,
        label: String(payload.label || '').trim() || 'Shared Key',
        handle: String(payload.handle || '').trim(),
        key: String(payload.key || ''),
      };
      const idx = keyring.findIndex((item) => item.id === id);
      if (idx >= 0) {
        keyring[idx] = entry;
      } else {
        keyring.unshift(entry);
      }
      const saved = await saveKeyring(keyring);
      return { ok: true, keyring: saved, entry };
    }

    case 'DELETE_KEY': {
      const keyring = await getKeyring();
      const saved = await saveKeyring(keyring.filter((item) => item.id !== payload.id));
      return { ok: true, keyring: saved };
    }

    case 'GET_STATUS': {
      const settings = await getSettings();
      const statusRes = await sendToOffscreen('GET_STATUS', {});
      return {
        ok: true,
        ...statusRes,
        settings,
      };
    }

    case 'PRELOAD': {
      const settings = await getSettings();
      return sendToOffscreen('PRELOAD', modelPayload(settings, payload));
    }

    case 'ENCODE':
    case 'ENCODE_THREAD':
    case 'DECODE':
    case 'DECODE_THREAD': {
      const settings = await getSettings();
      return sendToOffscreen(type, {
        ...payload,
        ...modelPayload(settings, payload),
        topic: payload.topic || payload.topicPrompt || settings.defaultTopic,
      });
    }

    case 'TRY_DECODE_KEYRING': {
      const [settings, keyring] = await Promise.all([getSettings(), getKeyring()]);
      const effectiveKeyring =
        Array.isArray(payload.keyring) && payload.keyring.length > 0
          ? payload.keyring
          : keyring;

      if (effectiveKeyring.length === 0) {
        return {
          ok: true,
          result: { ok: false, reason: 'EMPTY_KEYRING' },
        };
      }

      // Custom vibes are part of the keystream salt, so keyring decode has to try
      // every vibe this user has encoded or decoded with, not just the presets.
      const topics =
        Array.isArray(payload.topics) && payload.topics.length > 0
          ? payload.topics
          : [
              ...new Set([
                settings.defaultTopic || DEFAULT_TOPIC,
                DEFAULT_TOPIC,
                ...Object.keys(TOPIC_PRESETS),
                ...(Array.isArray(settings.customTopics) ? settings.customTopics : []),
              ]),
            ];

      return sendToOffscreen('TRY_DECODE_KEYRING', {
        ...payload,
        topics,
        keyring: effectiveKeyring,
        ...modelPayload(settings, payload),
      });
    }

    default:
      return { ok: false, error: `Unknown message type: ${type}` };
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return false;
  // Never intercept messages targeted at offscreen or progress broadcasts
  if (msg.target === 'offscreen' || msg.type === 'MODEL_PROGRESS') return false;

  handleMessage(msg)
    .then((res) => sendResponse(res))
    .catch((err) => {
      sendResponse({
        ok: false,
        error: err?.message || String(err),
      });
    });

  return true;
});
