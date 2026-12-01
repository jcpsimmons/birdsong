/**
 * Cover-vibe combobox shared by the popup and the X.com composer.
 *
 * The vibe is the user prompt the language model writes the cover post from.
 * It is also mixed into the keystream salt, so sender and receiver must use
 * the exact same text. Presets resolve to their prompt string, so typing a
 * preset's prompt by hand is identical to picking the preset.
 */
import { TOPIC_PRESETS, DEFAULT_TOPIC, resolveTopicPrompt } from '../../packages/core/src/index.js';

export const MAX_CUSTOM_VIBES = 8;
export const VIBE_MAX_CHARS = 160;

let datalistSeq = 0;

export function presetPrompts() {
  return Object.values(TOPIC_PRESETS);
}

/** Text the engine should use for whatever is in the box. */
export function vibeValue(input) {
  const text = String(input?.value ?? '').trim() || String(input?.dataset.vibeShadow ?? '').trim();
  return text ? text.slice(0, VIBE_MAX_CHARS) : resolveTopicPrompt(DEFAULT_TOPIC);
}

export function isPresetVibe(text) {
  return presetPrompts().includes(String(text || '').trim());
}

export function setVibe(input, topicOrPrompt) {
  if (!input) return;
  input.value = resolveTopicPrompt(topicOrPrompt);
  delete input.dataset.vibeShadow;
  input.placeholder = 'Type any vibe, or pick one';
}

/**
 * Turn a text input into a vibe combobox: presets and saved custom vibes in a
 * datalist, free text allowed. Clearing a preset on focus lets Chrome show
 * the whole list instead of filtering down to the one exact match.
 */
export function attachVibeCombo(input, { customVibes = [], doc = document } = {}) {
  if (!input) return;
  let list = input.list;
  if (!list) {
    list = doc.createElement('datalist');
    list.id = `birdsong-vibes-${++datalistSeq}`;
    input.after(list);
    input.setAttribute('list', list.id);
  }
  input.maxLength = VIBE_MAX_CHARS;
  input.autocomplete = 'off';
  input.spellcheck = false;
  fillVibeList(input, customVibes);

  if (!input.dataset.vibeBound) {
    input.dataset.vibeBound = '1';
    input.addEventListener('focus', () => {
      if (isPresetVibe(input.value)) {
        input.dataset.vibeShadow = input.value;
        input.placeholder = input.value;
        input.value = '';
      }
    });
    input.addEventListener('blur', () => {
      if (!input.value.trim() && input.dataset.vibeShadow) {
        input.value = input.dataset.vibeShadow;
      }
      delete input.dataset.vibeShadow;
      input.placeholder = 'Type any vibe, or pick one';
    });
  }
  if (!input.value) setVibe(input, DEFAULT_TOPIC);
}

export function fillVibeList(input, customVibes = []) {
  const list = input?.list;
  if (!list) return;
  list.textContent = '';
  const seen = new Set();
  const add = (text, label) => {
    if (!text || seen.has(text)) return;
    seen.add(text);
    const opt = list.ownerDocument.createElement('option');
    opt.value = text;
    if (label) opt.label = label;
    list.appendChild(opt);
  };
  for (const [id, prompt] of Object.entries(TOPIC_PRESETS)) add(prompt, `preset: ${id}`);
  for (const text of customVibes) add(text, 'custom');
}

/** Most-recent-first list of custom vibes, capped, with presets left out. */
export function rememberVibe(customVibes, text) {
  const clean = String(text || '').trim().slice(0, VIBE_MAX_CHARS);
  const prev = Array.isArray(customVibes) ? customVibes : [];
  if (!clean || isPresetVibe(clean)) return prev;
  return [clean, ...prev.filter((v) => v !== clean)].slice(0, MAX_CUSTOM_VIBES);
}

export { DEFAULT_TOPIC };
