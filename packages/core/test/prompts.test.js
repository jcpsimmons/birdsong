import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatSmolLM2Prompt,
  resolvePromptFormat,
  validateModelRepoId,
  MODELS,
} from '../src/prompts.js';

test('built-in model prompts are unchanged', () => {
  const t = 'Share a casual everyday thought.';
  assert.equal(
    formatSmolLM2Prompt('casual', { modelId: 'drjoshcsimmons/birdsong-smollm2-360m-onnx' }),
    `<|im_start|>user\n${t}<|im_end|>\n<|im_start|>assistant\n`,
  );
  const stock = formatSmolLM2Prompt('casual', { modelId: 'onnx-community/SmolLM2-135M-Instruct-ONNX' });
  assert.ok(stock.startsWith('<|im_start|>system\nWrite one short, casual'));
  assert.ok(stock.endsWith(`<|im_start|>user\n${t}<|im_end|>\n<|im_start|>assistant\n`));
  for (const id of Object.keys(MODELS)) {
    assert.equal(
      formatSmolLM2Prompt('tech', { modelId: id }),
      formatSmolLM2Prompt('tech', { modelId: id, promptFormat: MODELS[id].useSystemPrompt ? 'chatml-system' : 'chatml-user' }),
    );
  }
});

test('explicit promptFormat overrides model heuristics', () => {
  assert.equal(formatSmolLM2Prompt('hello there', { promptFormat: 'raw' }), 'hello there\n');
  assert.equal(resolvePromptFormat({ modelId: 'someone/other-model' }), 'chatml-system');
  assert.equal(resolvePromptFormat({ promptFormat: 'chatml-user', modelId: 'someone/other-model' }), 'chatml-user');
  assert.throws(() => resolvePromptFormat({ promptFormat: 'nope' }));
  assert.throws(() => formatSmolLM2Prompt('x', { promptFormat: 'chat-template' }));
});

test('validateModelRepoId', () => {
  assert.deepEqual(validateModelRepoId('  onnx-community/Qwen2.5-0.5B-Instruct '), {
    ok: true,
    id: 'onnx-community/Qwen2.5-0.5B-Instruct',
  });
  for (const bad of ['', 'noslash', 'https://huggingface.co/a/b', 'a/b/c', 'a/../b', '/b', 'a b/c']) {
    assert.equal(validateModelRepoId(bad).ok, false, bad);
  }
});
