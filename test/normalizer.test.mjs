import test from 'node:test'
import assert from 'node:assert/strict'
import { apply, normalizeGeminiToolCallStream } from '../index.js'

async function* values(items) {
  yield* items
}

async function collect(items) {
  return [...await Array.fromAsync(normalizeGeminiToolCallStream(values(items)))]
}

function toolCall(index, id, name, argumentsObject) {
  const args = JSON.stringify(argumentsObject)
  return [
    { type: 'block-start', index, blockType: 'tool-call' },
    { type: 'tool-call-delta', index, id, ...(name ? { name } : {}), argumentsDelta: args },
    { type: 'block-end', index, block: { type: 'tool-call', id, name: name ?? '', arguments: args } },
  ]
}

const usage = { type: 'usage', usage: { inputTokens: 7, outputTokens: 4 } }
const finish = { type: 'finish', reason: { kind: 'tool-calls' } }

function assembledCalls(chunks) {
  const blocks = new Map()
  for (const chunk of chunks) {
    if (chunk.type === 'block-start') blocks.set(chunk.index, { type: chunk.blockType, deltas: '' })
    if (chunk.type === 'tool-call-delta') {
      const block = blocks.get(chunk.index)
      block.id = chunk.id
      block.name = chunk.name
      block.deltas += chunk.argumentsDelta
    }
    if (chunk.type === 'block-end') blocks.get(chunk.index).complete = chunk.block
  }
  return [...blocks.values()]
    .filter((block) => block.type === 'tool-call')
    .map((block) => block.complete ?? { id: block.id, name: block.name, arguments: block.deltas })
}

test('passes a normal named Gemini call with valid JSON arguments', async () => {
  const input = [...toolCall(2, 'call-1', 'Search_memory', { query: 'Alice' }), usage, finish]
  const output = await collect(input)
  assert.deepEqual(assembledCalls(output), [
    { type: 'tool-call', id: 'call-1', name: 'Search_memory', arguments: '{"query":"Alice"}' },
  ])
  assert.deepEqual(output.slice(-2), [usage, finish])
})

test('merges an argument-only continuation only when its call ID matches', async () => {
  const input = [
    ...toolCall(0, 'call-search', 'Search_memory', { filters: { title: 'Alice' }, query: 'Alice' }),
    ...toolCall(1, 'call-search', '', { filters: { year: 2024 }, top_k: 5 }),
    usage,
    finish,
  ]
  const output = await collect(input)
  assert.deepEqual(assembledCalls(output), [
    {
      type: 'tool-call',
      id: 'call-search',
      name: 'Search_memory',
      arguments: '{"filters":{"title":"Alice","year":2024},"query":"Alice","top_k":5}',
    },
  ])
  assert.deepEqual(output.slice(-2), [usage, finish])
})

test('preserves adjacent named calls instead of merging them', async () => {
  const input = [
    ...toolCall(0, 'call-1', 'Search_memory', { query: 'first' }),
    ...toolCall(1, 'call-2', 'Trace_slot', { memory_id: 'M2' }),
    usage,
    finish,
  ]
  const output = await collect(input)
  assert.deepEqual(assembledCalls(output), [
    { type: 'tool-call', id: 'call-1', name: 'Search_memory', arguments: '{"query":"first"}' },
    { type: 'tool-call', id: 'call-2', name: 'Trace_slot', arguments: '{"memory_id":"M2"}' },
  ])
})


test('compacts block indexes and replay signatures when a continuation is removed', async () => {
  const signature = (thoughtSignature) => ({ type: 'tool-call', thoughtSignature })
  const input = [
    ...toolCall(0, 'call-1', 'Search_memory', { query: 'first' }),
    ...toolCall(1, 'call-1', '', { top_k: 5 }),
    { type: 'block-start', index: 2, blockType: 'text' },
    { type: 'text-delta', index: 2, text: 'done' },
    { type: 'block-end', index: 2, block: { type: 'text', text: 'done' } },
    { type: 'usage', usage: { inputTokens: 3, outputTokens: 2 } },
    {
      type: 'finish',
      reason: { kind: 'tool-calls' },
      replayState: { response: { provider: 'google' }, blocks: [signature('sig-1'), signature('sig-fragment'), { type: 'text', textSignature: 'sig-text' }] },
    },
  ]
  const output = await collect(input)
  assert.deepEqual(assembledCalls(output), [
    { type: 'tool-call', id: 'call-1', name: 'Search_memory', arguments: '{"query":"first","top_k":5}' },
  ])
  const textStart = output.find((chunk) => chunk.type === 'block-start' && chunk.blockType === 'text')
  const textDelta = output.find((chunk) => chunk.type === 'text-delta')
  assert.equal(textStart.index, 1)
  assert.equal(textDelta.index, 1)
  assert.deepEqual(output.at(-1).replayState.blocks, [signature('sig-1'), { type: 'text', textSignature: 'sig-text' }])
  assert.deepEqual(output.at(-2), { type: 'usage', usage: { inputTokens: 3, outputTokens: 2 } })
})

test('fails closed on a nameless call with no preceding named call', async () => {
  const input = [...toolCall(0, 'orphan', '', { query: 'unknown' }), usage, finish]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 0)
  assert.deepEqual(output.at(-2), usage)
  assert.equal(output.at(-1).type, 'finish')
  assert.equal(output.at(-1).reason.kind, 'error')
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
})

test('fails closed on a nameless block whose ID differs from the preceding call', async () => {
  const input = [
    ...toolCall(0, 'call-search', 'Search_memory', { query: 'Alice' }),
    ...toolCall(1, 'independent-call', '', { delete_all: true }),
    usage,
    finish,
  ]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 0)
  assert.equal(output.at(-1).reason.kind, 'error')
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
})

test('fails closed when reused indexes make replay signatures ambiguous', async () => {
  const signature = (thoughtSignature) => ({ type: 'tool-call', thoughtSignature })
  const input = [
    ...toolCall(0, 'repeat-1', 'Search_memory', { query: 'first' }),
    ...toolCall(0, 'repeat-2', 'Search_memory', { query: 'second' }),
    {
      type: 'finish',
      reason: { kind: 'tool-calls' },
      replayState: { response: { provider: 'google' }, blocks: [signature('signature-0')] },
    },
  ]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 0)
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
  assert.match(output.at(-1).reason.failure.message, /replay state/)
})

test('preserves valid text block boundaries after rejecting a tool call', async () => {
  const input = [
    ...toolCall(0, 'orphan', '', { query: 'unknown' }),
    { type: 'block-start', index: 1, blockType: 'text' },
    { type: 'text-delta', index: 1, text: 'still visible' },
    { type: 'block-end', index: 1, block: { type: 'text', text: 'still visible' } },
    usage,
    finish,
  ]
  const output = await collect(input)
  assert.deepEqual(output.filter((chunk) => ['block-start', 'text-delta', 'block-end'].includes(chunk.type)), [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: 'still visible' },
    { type: 'block-end', index: 0, block: { type: 'text', text: 'still visible' } },
  ])
  assert.equal(output.at(-1).reason.kind, 'error')
})

test('preserves __proto__ as JSON data while merging same-ID arguments', async () => {
  const specialArguments = '{"__proto__":{"admin":true}}'
  const input = [
    ...toolCall(0, 'same-call', 'Search_memory', { query: 'safe' }),
    { type: 'block-start', index: 1, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 1, id: 'same-call', argumentsDelta: specialArguments },
    { type: 'block-end', index: 1, block: { type: 'tool-call', id: 'same-call', name: '', arguments: specialArguments } },
    finish,
  ]
  const output = await collect(input)
  const [call] = assembledCalls(output)
  assert.equal(call.arguments, '{"query":"safe","__proto__":{"admin":true}}')
  assert.deepEqual(JSON.parse(call.arguments), JSON.parse('{"query":"safe","__proto__":{"admin":true}}'))
  assert.equal({}.admin, undefined)
})

test('rejects malformed or non-object tool arguments', async () => {
  const input = [
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: 'call-1', name: 'Search_memory', argumentsDelta: '[]' },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'call-1', name: 'Search_memory', arguments: '[]' } },
    usage,
    finish,
  ]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 0)
  assert.equal(output.at(-1).reason.kind, 'error')
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
})

test('does not modify unrelated text and reasoning chunks', async () => {
  const text = { type: 'text-delta', index: 0, text: 'before tool' }
  const reason = { type: 'reasoning-delta', index: 1, text: 'reasoning' }
  const input = [text, reason, ...toolCall(2, 'call-1', 'Search_memory', { query: 'x' }), usage, finish]
  const output = await collect(input)
  assert.deepEqual(output.slice(0, 2), [text, reason])
})


test('blocks saved nameless Gemini tool history before calling the provider', async (t) => {
  let listener
  let providerCalls = 0
  const logs = []
  apply({
    on(event, callback) { if (event === 'dispose') { t.after(callback); return () => {} }; assert.equal(event, 'llm/stream'); listener = callback; return () => {} },
    logger: { warn(message) { logs.push(message) } },
  })
  const stream = listener({
    provider: 'google',
    model: 'gemini-4-carbon',
    messages: [{ role: 'assistant', content: [{ type: 'tool-call', id: 'broken', name: '', arguments: '{}' }] }],
  }, () => { providerCalls++; return values([]) })
  const output = [...await Array.fromAsync(stream)]
  assert.equal(providerCalls, 0)
  assert.equal(output.length, 1)
  assert.equal(output[0].reason.failure.code, 'MALFORMED_RESPONSE')
  assert.match(output[0].reason.failure.message, /Start a new conversation/)
  assert.doesNotMatch(logs.join(' '), /broken|\{\}/)
})

test('passes non-Gemini routes through without inspecting history', async (t) => {
  let listener
  let providerCalls = 0
  apply({ on(event, callback) { if (event === 'dispose') t.after(callback); else listener = callback; return () => {} } })
  const response = values([usage, finish])
  const received = listener({ provider: 'openai', model: 'gpt-test', messages: [] }, () => {
    providerCalls++
    return response
  })
  assert.equal(received, response)
  assert.equal(providerCalls, 1)
})
test('fails terminally when a tool-call stream ends after flushing a call but before finish', async () => {
  const input = [
    ...toolCall(0, 'call-1', 'Search_memory', { query: 'Alice' }),
    { type: 'block-start', index: 1, blockType: 'text' },
    { type: 'text-delta', index: 1, text: 'partial answer' },
    { type: 'block-end', index: 1, block: { type: 'text', text: 'partial answer' } },
  ]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 1)
  assert.equal(output.at(-1).type, 'finish')
  assert.equal(output.at(-1).reason.kind, 'error')
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
  assert.match(output.at(-1).reason.failure.message, /without a terminal finish/)
})

test('rejects missing or out-of-range replay-state block mappings before emitting buffered calls', async () => {
  const signature = (thoughtSignature) => ({ type: 'tool-call', thoughtSignature })
  const sparseBlocks = [signature('block-0')]
  sparseBlocks.length = 2
  const cases = [
    { sourceIndex: 2, blocks: [signature('only-block-0')] },
    { sourceIndex: 1, blocks: sparseBlocks },
    { sourceIndex: 1, blocks: [signature('block-0'), undefined] },
  ]
  for (const { sourceIndex, blocks } of cases) {
    const input = [
      ...toolCall(sourceIndex, 'call-1', 'Search_memory', { query: 'Alice' }),
      { type: 'finish', reason: { kind: 'tool-calls' }, replayState: { response: { provider: 'google' }, blocks } },
    ]
    const output = await collect(input)
    assert.equal(assembledCalls(output).length, 0)
    assert.equal(output.at(-1).reason.kind, 'error')
    assert.match(output.at(-1).reason.failure.message, /missing a required source block entry/)
  }
})

test('does not leave a partial tool block executable at end of stream', async () => {
  const input = [
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: 'call-1', name: 'Search_memory', argumentsDelta: '{' },
  ]
  const output = await collect(input)
  assert.equal(assembledCalls(output).length, 0)
  assert.equal(output.at(-1).type, 'finish')
  assert.equal(output.at(-1).reason.kind, 'error')
  assert.equal(output.at(-1).reason.failure.code, 'MALFORMED_RESPONSE')
})
