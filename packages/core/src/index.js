/**
 * Birdsong core pure-ESM codec library.
 */

export { BirdsongEngine } from './engine.js';
export {
  MODELS,
  TOPIC_PRESETS,
  DEFAULT_TOPIC,
  DEFAULT_PARAMS,
  resolveTopicPrompt,
  formatSmolLM2Prompt,
  resolvePromptFormat,
  validateModelRepoId,
  PROMPT_FORMATS,
  CUSTOM_DTYPES,
} from './prompts.js';
export { compress, decompress, packText, unpackText } from './compress.js';
export { normalizeHandle, deriveKeystream, computeMac16 } from './crypto.js';
export {
  encodePacket,
  decodePacket,
  splitIntoPackets,
  estimateFit,
} from './packet.js';
export {
  ArithEncoder,
  ArithDecoder,
  buildCdfFromLogits,
  filterSafeCandidates,
  bytesToBits,
  bitsToBytes,
} from './arith.js';
