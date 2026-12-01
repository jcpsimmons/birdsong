/**
 * Model metadata, topic presets, and SmolLM2 ChatML prompt formatting for Birdsong v1.
 */

export const MODELS = Object.freeze({
  'drjoshcsimmons/birdsong-smollm2-360m-onnx': Object.freeze({
    id: 'drjoshcsimmons/birdsong-smollm2-360m-onnx',
    label: 'Birdsong SmolLM2 360M (Fine-Tuned, Recommended)',
    defaultDtype: 'int8',
    dtypes: Object.freeze(['int8', 'fp32']),
    sizeMB: 364,
    useSystemPrompt: false,
  }),
  'onnx-community/SmolLM2-360M-Instruct-ONNX': Object.freeze({
    id: 'onnx-community/SmolLM2-360M-Instruct-ONNX',
    label: 'SmolLM2 360M Instruct (Stock)',
    defaultDtype: 'int8',
    dtypes: Object.freeze(['int8', 'q4f16', 'fp32']),
    sizeMB: 363,
    useSystemPrompt: true,
  }),
  'onnx-community/SmolLM2-135M-Instruct-ONNX': Object.freeze({
    id: 'onnx-community/SmolLM2-135M-Instruct-ONNX',
    label: 'SmolLM2 135M Instruct (Fast / Light)',
    defaultDtype: 'int8',
    dtypes: Object.freeze(['int8', 'fp32']),
    sizeMB: 136,
    useSystemPrompt: true,
  }),
});

export const PROMPT_FORMATS = Object.freeze({
  'chatml-user': 'ChatML, user turn only (like the fine-tuned Birdsong model)',
  'chatml-system': 'ChatML with the Birdsong system prompt (like stock SmolLM2)',
  raw: 'Raw: the vibe text followed by a newline, no chat markup',
  'chat-template': "The tokenizer's own chat template, user turn only",
});

export const CUSTOM_DTYPES = Object.freeze(['int8', 'q4f16', 'fp16', 'fp32', 'q4']);

const HF_REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

/**
 * Validate a Hugging Face repo id typed by the user.
 * @param {string} raw
 * @returns {{ ok: true, id: string } | { ok: false, error: string }}
 */
export function validateModelRepoId(raw) {
  const id = String(raw ?? '').trim();
  if (!id) return { ok: false, error: 'Enter a Hugging Face repo id like owner/model-name.' };
  if (/^https?:\/\//i.test(id)) {
    return { ok: false, error: 'Use the repo id (owner/model-name), not a URL.' };
  }
  if (!HF_REPO_RE.test(id) || id.includes('..')) {
    return { ok: false, error: `"${id}" is not a valid repo id. Expected owner/model-name.` };
  }
  return { ok: true, id };
}

export const TOPIC_PRESETS = Object.freeze({
  casual: 'Share a casual everyday thought.',
  coffee: 'Mention something nice about your morning coffee.',
  tech: 'Share a quick observation about technology today.',
  walk: 'Write a brief thought from an evening walk.',
  book: 'Share a quick thought about a book or show.',
});

export const DEFAULT_TOPIC = 'casual';

export const DEFAULT_PARAMS = Object.freeze({
  modelId: 'drjoshcsimmons/birdsong-smollm2-360m-onnx',
  dtype: 'int8',
  device: 'wasm',
  temperature: 1.10,
  topK: 64,
  maxChars: 280,
});

const SYSTEM_PROMPT =
  'Write one short, casual, natural-sounding post for X under 280 characters. ' +
  'No hashtags, no @mentions, no links, no quotes, single paragraph.';

/**
 * Determine whether a model ID uses the legacy stock system prompt or the
 * leak-free user-only prompt trained into drjoshcsimmons/birdsong-smollm2-360m-onnx.
 *
 * @param {string} [modelId]
 * @returns {boolean}
 */
export function usesSystemPrompt(modelId = DEFAULT_PARAMS.modelId) {
  if (MODELS[modelId]) return Boolean(MODELS[modelId].useSystemPrompt);
  return !String(modelId || '').toLowerCase().includes('birdsong');
}

/**
 * Pick the prompt format for a model. An explicit promptFormat wins, then the
 * legacy useSystemPrompt flag, then the built-in MODELS table / id heuristic.
 *
 * @param {{ promptFormat?: string, useSystemPrompt?: boolean, modelId?: string }} [opts]
 * @returns {string}
 */
export function resolvePromptFormat({ promptFormat, useSystemPrompt, modelId } = {}) {
  if (promptFormat !== undefined && promptFormat !== null && promptFormat !== '') {
    if (!Object.hasOwn(PROMPT_FORMATS, promptFormat)) {
      throw new Error(`Unknown prompt format: ${promptFormat}`);
    }
    return promptFormat;
  }
  const withSys = useSystemPrompt !== undefined ? Boolean(useSystemPrompt) : usesSystemPrompt(modelId);
  return withSys ? 'chatml-system' : 'chatml-user';
}

/**
 * Resolve either a TOPIC_PRESETS key (e.g. 'casual') or a raw prompt string
 * to the exact topic_prompt string used in prompts and cryptographic salts.
 *
 * @param {string} [topic]
 * @returns {string}
 */
export function resolveTopicPrompt(topic) {
  if (topic === undefined || topic === null || topic === '') {
    return TOPIC_PRESETS[DEFAULT_TOPIC];
  }
  if (Object.hasOwn(TOPIC_PRESETS, topic)) {
    return TOPIC_PRESETS[topic];
  }
  return String(topic);
}

/**
 * Format a topic prompt into the exact SmolLM2 ChatML prompt string.
 *
 * @param {string} [topicPrompt]
 * @param {{ useSystemPrompt?: boolean, modelId?: string, promptFormat?: string }} [opts]
 * @returns {string}
 */
export function formatSmolLM2Prompt(
  topicPrompt = TOPIC_PRESETS[DEFAULT_TOPIC],
  { useSystemPrompt, modelId, promptFormat } = {},
) {
  const resolved = resolveTopicPrompt(topicPrompt);
  const format = resolvePromptFormat({ promptFormat, useSystemPrompt, modelId });
  if (format === 'chat-template') {
    throw new Error('chat-template prompts need a tokenizer; use BirdsongEngine');
  }
  if (format === 'raw') return `${resolved}\n`;
  if (format === 'chatml-system') {
    return (
      `<|im_start|>system\n${SYSTEM_PROMPT}<|im_end|>\n` +
      `<|im_start|>user\n${resolved}<|im_end|>\n` +
      `<|im_start|>assistant\n`
    );
  }
  return `<|im_start|>user\n${resolved}<|im_end|>\n<|im_start|>assistant\n`;
}
