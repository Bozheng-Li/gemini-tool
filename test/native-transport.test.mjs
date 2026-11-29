import test from 'node:test'
import assert from 'node:assert/strict'
import { installNativeTransport, withNativeTransport, synchronousCasaUrl } from '../native-transport.js'

const target = 'https://apikey.casa/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse'
const payload = { candidates: [{ content: { role: 'model', parts: [{ functionCall: { name: 'echo', args: { n: 7 } }, thoughtSignature: 'sig' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 10 } }
async function scopedCall(fn) { let value; async function* source() { value = await fn(); yield value } await Array.fromAsync(withNativeTransport(source)); return value }

test('matches only CASA Native Gemini streaming URL', () => {
  assert.equal(synchronousCasaUrl(target), 'https://apikey.casa/v1beta/models/gemini-4-carbon:generateContent')
  for (const url of ['https://evil.test/v1beta/models/gemini-4-carbon:streamGenerateContent', 'https://apikey.casa/v1/chat/completions', 'https://apikey.casa/v1beta/models/gpt-6:streamGenerateContent']) assert.equal(synchronousCasaUrl(url), undefined)
})

test('outside scope passes original fetch arguments unchanged', async () => {
  const calls = []; const original = async (...args) => { calls.push(args); return new Response('unchanged') }
  const object = { fetch: original }; const dispose = installNativeTransport({ fetchObject: object })
  try { const init = { method: 'POST', body: '{}' }; const result = await object.fetch(target, init); assert.equal(await result.text(), 'unchanged'); assert.deepEqual(calls, [[target, init]]) } finally { dispose() }
  assert.equal(object.fetch, original)
})

test('scope switches one POST to sync and retains full payload including signatures and usage', async () => {
  const calls = []; const object = { fetch: async (...args) => { calls.push(args); return new Response(JSON.stringify(payload), { headers: { 'content-type': 'application/json', 'content-length': '123', 'content-encoding': 'gzip' } }) } }
  const dispose = installNativeTransport({ fetchObject: object })
  try {
    const result = await scopedCall(() => object.fetch(target, { method: 'POST', headers: { 'x-goog-api-key': 'synthetic-not-real' }, body: '{"contents":[]}' }))
    assert.equal(calls.length, 1); assert.match(calls[0][0], /:generateContent$/)
    assert.equal(await new Response(calls[0][1].body).text(), '{"contents":[]}')
    assert.equal(calls[0][1].headers.get('x-goog-api-key'), 'synthetic-not-real')
    assert.equal(result.headers.get('content-encoding'), null)
    assert.equal(await result.text(), `data: ${JSON.stringify(payload)}\n\n`)
  } finally { dispose() }
})

test('malformed sync payload fails rather than guessing anonymous call names', async () => {
  const bad = structuredClone(payload); bad.candidates[0].content.parts[0].functionCall.name = ''
  const object = { fetch: async () => new Response(JSON.stringify(bad)) }; const dispose = installNativeTransport({ fetchObject: object })
  try { await assert.rejects(scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' })), /invalid function call/) } finally { dispose() }
})

test('HTTP failures pass through without converted success SSE', async () => {
  const object = { fetch: async () => new Response('rate limited', { status: 429 }) }; const dispose = installNativeTransport({ fetchObject: object })
  try { const result = await scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' })); assert.equal(result.status, 429); assert.equal(await result.text(), 'rate limited') } finally { dispose() }
})

test('simultaneous scoped and unscoped calls remain isolated', async () => {
  const paths = []; const object = { fetch: async (url) => { paths.push(String(url)); return new Response(JSON.stringify(payload)) } }
  const dispose = installNativeTransport({ fetchObject: object })
  try { await Promise.all([scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' })), object.fetch(target, { method: 'POST', body: '{}' })]); assert.equal(paths.filter(p => p.includes(':generateContent')).length, 1); assert.equal(paths.filter(p => p.includes(':streamGenerateContent')).length, 1) } finally { dispose() }
})

test('abort during JSON body wait rejects promptly', async () => {
  const controller = new AbortController(); let started
  const reading = new Promise(resolve => { started = resolve })
  const object = { fetch: async () => new Response(new ReadableStream({ pull() { started() } })) }
  const dispose = installNativeTransport({ fetchObject: object })
  try {
    const operation = scopedCall(() => object.fetch(target, { method: 'POST', body: '{}', signal: controller.signal }))
    const rejected = assert.rejects(operation, { name: 'AbortError' })
    await reading; controller.abort(); await rejected
  } finally { dispose() }
})

test('invalid JSON, HTTP-200 error objects and incomplete responses reject', async () => {
  for (const body of ['not-json', JSON.stringify({ error: { message: 'synthetic error' } }), JSON.stringify({ candidates: [{ content: { parts: [] } }] })]) {
    const object = { fetch: async () => new Response(body) }; const dispose = installNativeTransport({ fetchObject: object })
    try { await assert.rejects(scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' }))) } finally { dispose() }
  }
})

test('oversized JSON body is bounded', async () => {
  const object = { fetch: async () => new Response(new Uint8Array(32 * 1024 * 1024 + 1)) }; const dispose = installNativeTransport({ fetchObject: object })
  try { await assert.rejects(scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' })), /32 MiB/) } finally { dispose() }
})

test('dispose preserves a later wrapper and makes the disposed layer inert', async () => {
  const paths = []; const original = async url => { paths.push(String(url)); return new Response('{}') }; const object = { fetch: original }
  const dispose = installNativeTransport({ fetchObject: object }); const installed = object.fetch
  const later = (...args) => installed(...args); object.fetch = later; dispose()
  assert.equal(object.fetch, later)
  await scopedCall(() => object.fetch(target, { method: 'POST', body: '{}' }))
  assert.deepEqual(paths, [target])
})

test('abort signal propagates to underlying request', async () => {
  const controller = new AbortController(); let observed
  const object = { fetch: async (_url, init) => { observed = init.signal; return new Response(JSON.stringify(payload)) } }; const dispose = installNativeTransport({ fetchObject: object })
  try { await scopedCall(() => object.fetch(new Request(target, { method: 'POST', body: '{}', signal: controller.signal }))); controller.abort(); assert.equal(observed.aborted, true) } finally { dispose() }
})
