import { env } from '@huggingface/transformers';
import {
  BirdsongEngine,
  MODELS,
  DEFAULT_TOPIC,
  TOPIC_PRESETS,
  validateModelRepoId,
  CUSTOM_DTYPES,
} from '../../packages/core/src/index.js';

// CRITICAL for Chrome MV3 CSP: never fetch ORT Wasm binaries from a remote CDN.
const WASM_BASE = chrome.runtime.getURL('wasm/');
env.allowLocalModels = false;
env.allowRemoteModels = true;
env.remoteHost = 'https://huggingface.co/';
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.wasmPaths = WASM_BASE;
  // Single-threaded Wasm avoids SharedArrayBuffer / COOP-COEP requirements in extension pages.
  if (!self.crossOriginIsolated) {
    env.backends.onnx.wasm.numThreads = 1;
  }
}

const DEFAULT_CONFIG = resolveDefaultConfig();

let cachedEngine = null;
let cachedConfigKey = null;
let loadPromise = null;
let state = {
  status: 'idle', // 'idle' | 'loading' | 'ready' | 'error'
  modelId: DEFAULT_CONFIG.modelId,
  dtype: DEFAULT_CONFIG.dtype,
  device: DEFAULT_CONFIG.device,
  promptFormat: undefined,
  progress: null,
  error: null,
};

function resolveDefaultConfig() {
  const list = Array.isArray(MODELS) ? MODELS : Object.values(MODELS || {});
  const primary = list[0];
  return {
    modelId: primary?.id || primary?.modelId || 'drjoshcsimmons/birdsong-smollm2-360m-onnx',
    dtype: primary?.defaultDtype || primary?.dtype || 'int8',
    device: primary?.device || 'wasm',
  };
}

function normalizeConfig(opts = {}) {
  const modelId = String(opts.modelId || state.modelId || DEFAULT_CONFIG.modelId).trim();
  const device = opts.device || state.device || DEFAULT_CONFIG.device;
  const modelMeta = MODELS?.[modelId];
  if (!modelMeta) {
    // Custom (bring-your-own) model: trust the requested dtype and prompt format.
    const check = validateModelRepoId(modelId);
    if (!check.ok) throw new Error(check.error);
    const dtype = opts.dtype || 'int8';
    if (!CUSTOM_DTYPES.includes(dtype)) throw new Error(`Unsupported dtype: ${dtype}`);
    return { modelId, dtype, device, promptFormat: opts.promptFormat || 'chatml-user' };
  }
  const supportedDtypes = modelMeta.dtypes || ['int8'];
  let dtype = opts.dtype || (device === 'webgpu' && supportedDtypes.includes('q4f16') ? 'q4f16' : (modelMeta.defaultDtype || 'int8'));
  if (!supportedDtypes.includes(dtype)) {
    dtype = modelMeta.defaultDtype || 'int8';
  }
  return { modelId, dtype, device, promptFormat: undefined };
}

function configKey(cfg) {
  return `${cfg.modelId}::${cfg.dtype}::${cfg.device}::${cfg.promptFormat || ''}`;
}

/** Turn raw transformers.js load failures into something a user can act on. */
function explainLoadError(err, cfg) {
  const raw = err?.message || String(err);
  const isBuiltin = Boolean(MODELS?.[cfg.modelId]);
  if (isBuiltin) return raw;
  const suffix = cfg.dtype === 'fp32' ? 'model.onnx' : `model_${cfg.dtype}.onnx`;
  if (/404|not found|could not locate|Could not locate/i.test(raw)) {
    return `Could not find ${cfg.modelId} (${cfg.dtype}) on Hugging Face. The repo needs tokenizer files and onnx/${suffix}. Check the repo id and dtype. (${raw})`;
  }
  if (/401|403|gated|unauthorized/i.test(raw)) {
    return `${cfg.modelId} is private or gated, so the extension cannot download it. (${raw})`;
  }
  if (/Failed to fetch|NetworkError|network/i.test(raw)) {
    return `Network error while downloading ${cfg.modelId}. Check your connection and try again. (${raw})`;
  }
  return `Could not load ${cfg.modelId} (${cfg.dtype}): ${raw}`;
}

function broadcastProgress(extra = {}) {
  try {
    chrome.runtime
      .sendMessage({
        type: 'MODEL_PROGRESS',
        ...state,
        ...extra,
      })
      .catch(() => {});
  } catch {
    // Ignore when no UI listeners are open
  }
}

async function ensureEngineLoaded(opts = {}) {
  const cfg = normalizeConfig(opts);
  const key = configKey(cfg);

  if (cachedEngine && cachedConfigKey === key && state.status === 'ready') {
    return cachedEngine;
  }

  if (loadPromise && cachedConfigKey === key) {
    return loadPromise;
  }

  // Reconfigure if model/dtype/device changed
  if (cachedEngine && cachedConfigKey !== key) {
    try {
      if (typeof cachedEngine.dispose === 'function') {
        await cachedEngine.dispose();
      }
    } catch {
      // Ignore disposal errors
    }
    cachedEngine = null;
    loadPromise = null;
  }

  cachedConfigKey = key;
  state = {
    status: 'loading',
    modelId: cfg.modelId,
    dtype: cfg.dtype,
    device: cfg.device,
    promptFormat: cfg.promptFormat,
    progress: { status: 'initiate', progress: 0 },
    error: null,
  };
  broadcastProgress();

  const engine = new BirdsongEngine({
    modelId: cfg.modelId,
    dtype: cfg.dtype,
    device: cfg.device,
    promptFormat: cfg.promptFormat,
    wasmPaths: WASM_BASE,
    onProgress: (info) => {
      state.progress = info;
      broadcastProgress({ progressInfo: info });
    },
  });

  loadPromise = (async () => {
    try {
      await engine.load();
      cachedEngine = engine;
      state = {
        ...state,
        status: 'ready',
        progress: { status: 'ready', progress: 100 },
        error: null,
      };
      broadcastProgress();
      return engine;
    } catch (err) {
      cachedEngine = null;
      cachedConfigKey = null;
      state = {
        ...state,
        status: 'error',
        error: explainLoadError(err, cfg),
      };
      broadcastProgress();
      throw new Error(state.error);
    } finally {
      loadPromise = null;
    }
  })();

  return loadPromise;
}

function buildTopicList(topics) {
  if (Array.isArray(topics) && topics.length > 0) return topics;
  const keys = Array.isArray(TOPIC_PRESETS)
    ? TOPIC_PRESETS.map((p) => (typeof p === 'string' ? p : p.id || p.prompt)).filter(Boolean)
    : Object.keys(TOPIC_PRESETS || {});
  return [...new Set([DEFAULT_TOPIC, ...keys])];
}

async function handleRequest(msg) {
  const { type, payload = {} } = msg;

  switch (type) {
    case 'GET_STATUS': {
      return { ok: true, ...state };
    }

    case 'PRELOAD': {
      await ensureEngineLoaded(payload);
      return { ok: true, ...state };
    }

    case 'ENCODE': {
      const engine = await ensureEngineLoaded(payload);
      const result = await engine.encode(payload.message ?? '', {
        key: payload.key ?? '',
        handle: payload.handle ?? '',
        topic: payload.topic || payload.topicPrompt || DEFAULT_TOPIC,
      });
      return { ok: true, result };
    }

    case 'ENCODE_THREAD': {
      const engine = await ensureEngineLoaded(payload);
      const result = await engine.encodeThread(payload.message ?? '', {
        key: payload.key ?? '',
        handle: payload.handle ?? '',
        topic: payload.topic || payload.topicPrompt || DEFAULT_TOPIC,
      });
      return { ok: true, result };
    }

    case 'DECODE': {
      const engine = await ensureEngineLoaded(payload);
      const result = await engine.decode(payload.coverText ?? '', {
        key: payload.key ?? '',
        handle: payload.handle ?? '',
        topic: payload.topic || payload.topicPrompt || DEFAULT_TOPIC,
      });
      return { ok: true, result };
    }

    case 'DECODE_THREAD': {
      const engine = await ensureEngineLoaded(payload);
      const result = await engine.decodeThread(payload.tweets ?? [], {
        key: payload.key ?? '',
        handle: payload.handle ?? '',
        topic: payload.topic || payload.topicPrompt || DEFAULT_TOPIC,
      });
      return { ok: true, result };
    }

    case 'TRY_DECODE_KEYRING': {
      const engine = await ensureEngineLoaded(payload);
      const result = await engine.tryDecodeWithKeyring(payload.coverText ?? '', {
        handle: payload.handle ?? '',
        keyring: Array.isArray(payload.keyring) ? payload.keyring : [],
        topics: buildTopicList(payload.topics),
      });
      return { ok: true, result };
    }

    default:
      return { ok: false, error: `Unknown offscreen message type: ${type}` };
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== 'offscreen') return false;

  handleRequest(msg)
    .then((res) => sendResponse(res))
    .catch((err) => {
      sendResponse({
        ok: false,
        error: err?.message || String(err),
      });
    });

  return true; // keep channel open for async response
});
