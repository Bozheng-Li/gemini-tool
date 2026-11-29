import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { normalizeGeminiToolCallStream } from '../index.js'

// Use the installed production BlockAssembler and Google's production message converter.
// The stream fixture is synthetic and offline; no model key or HTTP request is used.
const installationRoot = 'D:/deepseek-harness/resources/app.asar/dsh/node_modules/@deepseek-ai/dsh'
const require = createRequire(pathToFileURL(`${installationRoot}/package.json`))
const llm = await import(pathToFileURL(require.resolve('@deepseek-ai/dsh-llm')).href)
const googleSharedPath = 'D:/deepseek-harness/resources/app.asar/dsh/node_modules/@earendil-works/pi-ai/dist/api/google-shared.js'
const { convertMessages } = await import(pathToFileURL(googleSharedPath).href)

async function* source(items) { yield* items }

const signature = (thoughtSignature) => ({ type: 'tool-call', thoughtSignature })
const fixture = [
  { type: 'block-start', index: 0, blockType: 'tool-call' },
  { type: 'tool-call-delta', index: 0, id: 'call-google-1', name: 'Search_memory', argumentsDelta: '{"query":"Gemini"}' },
  { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'call-google-1', name: 'Search_memory', arguments: '{"query":"Gemini"}' } },
  { type: 'block-start', index: 1, blockType: 'tool-call' },
  { type: 'tool-call-delta', index: 1, id: 'call-google-1', argumentsDelta: '{"top_k":3}' },
  { type: 'block-end', index: 1, block: { type: 'tool-call', id: 'call-google-1', name: '', arguments: '{"top_k":3}' } },
  { type: 'usage', usage: { inputTokens: 8, outputTokens: 3 } },
  {
    type: 'finish',
    reason: { kind: 'tool-calls' },
    replayState: { response: { kind: 'pi-ai', version: 2 }, blocks: [signature('c2lnbmF0dXJlMQ=='), signature('Y29udGludWF0aW9u')] },
  },
]

const normalized = [...await Array.fromAsync(normalizeGeminiToolCallStream(source(fixture)))]
const assembler = new llm.BlockAssembler()
for (const chunk of normalized) assembler.push(chunk)
const assistant = assembler.message({ provider: 'google', model: 'gemini-4-test' })
const replay = assembler.replayState
assert.deepEqual(assistant.content, [
  { type: 'tool-call', id: 'call-google-1', name: 'Search_memory', arguments: '{"query":"Gemini","top_k":3}' },
])
assert.deepEqual(replay.blocks, [signature('c2lnbmF0dXJlMQ==')])

// This is the provider-neutral replay content shape produced by the installed
// pi-ai adapter's replay translator; the Google converter below is the exact
// production serializer used before Google GenAI dispatch.
const nativeAssistant = {
  role: 'assistant',
  provider: 'google',
  model: 'gemini-4-test',
  api: 'google-generative-ai',
  content: assistant.content.map((block) => ({
    type: 'toolCall',
    id: block.id,
    name: block.name,
    arguments: JSON.parse(block.arguments),
    thoughtSignature: replay.blocks[0]?.thoughtSignature,
  })),
}
const model = {
  id: 'gemini-4-test',
  provider: 'google',
  input: ['text'],
  baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
  contextWindow: 128000,
  maxTokens: 8192,
}
const encoded = convertMessages(model, { messages: [nativeAssistant] })
const functionCall = encoded[0].parts[0].functionCall
assert.equal(functionCall.name, 'Search_memory')
assert.deepEqual(functionCall.args, { query: 'Gemini', top_k: 3 })
assert.equal(functionCall.id, 'call-google-1')
console.log(JSON.stringify({
  productionBlockAssembler: 'passed',
  coalescedAssistantBlock: assistant.content[0],
  remappedReplayBlocks: replay.blocks,
  productionGeminiFunctionCall: functionCall,
}))

// CASA's Chat streaming path has been observed to reuse index: 0 for distinct
// calls with the same function name. DSH's BlockAssembler must receive distinct
// indexes so separate argument objects are not coalesced into invalid JSON.
const duplicateIndexFixture = [
  { type: 'block-start', index: 0, blockType: 'tool-call' },
  { type: 'tool-call-delta', index: 0, id: 'repeat-1', name: 'Search_memory', argumentsDelta: '{"query":"first"}' },
  { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'repeat-1', name: 'Search_memory', arguments: '{"query":"first"}' } },
  { type: 'block-start', index: 0, blockType: 'tool-call' },
  { type: 'tool-call-delta', index: 0, id: 'repeat-2', name: 'Search_memory', argumentsDelta: '{"query":"second"}' },
  { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'repeat-2', name: 'Search_memory', arguments: '{"query":"second"}' } },
  { type: 'finish', reason: { kind: 'tool-calls' } },
]
const duplicateIndexNormalized = [...await Array.fromAsync(normalizeGeminiToolCallStream(source(duplicateIndexFixture)))]
const duplicateIndexAssembler = new llm.BlockAssembler()
for (const chunk of duplicateIndexNormalized) duplicateIndexAssembler.push(chunk)
const duplicateIndexMessage = duplicateIndexAssembler.message({ provider: 'google', model: 'gemini-4-test' })
assert.deepEqual(duplicateIndexMessage.content, [
  { type: 'tool-call', id: 'repeat-1', name: 'Search_memory', arguments: '{"query":"first"}' },
  { type: 'tool-call', id: 'repeat-2', name: 'Search_memory', arguments: '{"query":"second"}' },
])
const duplicateNativeAssistant = {
  role: 'assistant',
  provider: 'google',
  model: 'gemini-4-test',
  api: 'google-generative-ai',
  content: duplicateIndexMessage.content.map((block) => ({
    type: 'toolCall',
    id: block.id,
    name: block.name,
    arguments: JSON.parse(block.arguments),
  })),
}
const duplicateEncoded = convertMessages(model, { messages: [duplicateNativeAssistant] })
assert.deepEqual(duplicateEncoded[0].parts.map((part) => part.functionCall).filter(Boolean), [
  { name: 'Search_memory', args: { query: 'first' }, id: 'repeat-1' },
  { name: 'Search_memory', args: { query: 'second' }, id: 'repeat-2' },
])

// A full call may be flushed when following text arrives. If the source then
// ends without finish, DSH's AgentLoop must see an error terminal, not its
// default successful stop (which would dispatch assembled tool calls).
const unterminatedFixture = [
  { type: 'block-start', index: 0, blockType: 'tool-call' },
  { type: 'tool-call-delta', index: 0, id: 'unterminated-call', name: 'Search_memory', argumentsDelta: '{"query":"x"}' },
  { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'unterminated-call', name: 'Search_memory', arguments: '{"query":"x"}' } },
  { type: 'block-start', index: 1, blockType: 'text' },
  { type: 'text-delta', index: 1, text: 'partial' },
  { type: 'block-end', index: 1, block: { type: 'text', text: 'partial' } },
]
const unterminatedNormalized = [...await Array.fromAsync(normalizeGeminiToolCallStream(source(unterminatedFixture)))]
const unterminatedAssembler = new llm.BlockAssembler()
for (const chunk of unterminatedNormalized) unterminatedAssembler.push(chunk)
assert.equal(unterminatedAssembler.finish.kind, 'error')
assert.equal(unterminatedAssembler.finish.failure.code, 'MALFORMED_RESPONSE')

// Repeated indexes already flushed before text are still rejected if the final
// provider replay state cannot identify the original per-block signatures.
const ambiguousReplayFixture = [
  ...duplicateIndexFixture.slice(0, 6),
  { type: 'block-start', index: 1, blockType: 'text' },
  { type: 'text-delta', index: 1, text: 'partial' },
  { type: 'block-end', index: 1, block: { type: 'text', text: 'partial' } },
  { type: 'finish', reason: { kind: 'tool-calls' }, replayState: { response: { provider: 'google' }, blocks: [signature('sig-0'), signature('sig-1'), { type: 'text', textSignature: 'text-sig' }] } },
]
const ambiguousReplayNormalized = [...await Array.fromAsync(normalizeGeminiToolCallStream(source(ambiguousReplayFixture)))]
const ambiguousReplayAssembler = new llm.BlockAssembler()
for (const chunk of ambiguousReplayNormalized) ambiguousReplayAssembler.push(chunk)
assert.equal(ambiguousReplayAssembler.finish.kind, 'error')
assert.equal(ambiguousReplayAssembler.finish.failure.code, 'MALFORMED_RESPONSE')
