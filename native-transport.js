import { AsyncLocalStorage } from 'node:async_hooks'

const scope = new AsyncLocalStorage()
const MAX_RESPONSE_BYTES = 32 * 1024 * 1024
const REQUEST_TIMEOUT_MS = 240000 // below DSH pi-ai's 300s idle watchdog

async function readBoundedJson(response, signal) {
  const reader = response.body?.getReader()
  if (!reader) throw new Error('CASA Gemini synchronous response has no body')
  const chunks = []
  let size = 0
  const abort = () => { void reader.cancel().catch(() => {}) }
  signal.addEventListener('abort', abort, { once: true })
  try {
    signal.throwIfAborted()
    while (true) {
      const { done, value } = await reader.read()
      signal.throwIfAborted()
      if (done) break
      size += value.byteLength
      if (size > MAX_RESPONSE_BYTES) throw new Error('CASA Gemini synchronous response exceeds 32 MiB limit')
      chunks.push(value)
    }
    return JSON.parse(Buffer.concat(chunks).toString('utf8'))
  } finally {
    signal.removeEventListener('abort', abort)
    void reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

export function synchronousCasaUrl(input) {
  const value = input instanceof Request ? input.url : String(input)
  let url
  try { url = new URL(value) } catch { return undefined }
  if (url.origin !== 'https://apikey.casa'
    || !/^\/v1beta\/models\/gemini-[^/]+:streamGenerateContent$/.test(url.pathname)) return undefined
  url.pathname = url.pathname.replace(/:streamGenerateContent$/, ':generateContent')
  url.searchParams.delete('alt')
  return url.href
}

// A full native response retains function names, argument objects, finish reason,
// usage and thought signatures. Do NOT infer associations between nameless SSE
// parts: this upstream does not supply call IDs for its argument-only fragments.
export function installNativeTransport({ fetchObject = globalThis, onConverted } = {}) {
  const originalFetch = fetchObject.fetch
  let active = true
  const wrappedFetch = async function (input, init) {
    const url = active && scope.getStore() ? synchronousCasaUrl(input) : undefined
    if (url === undefined) return originalFetch.call(this, input, init)
    const request = new Request(input, init)
    if (request.method !== 'POST') return originalFetch.call(this, input, init)
    const signal = AbortSignal.any([request.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)])
    const headers = new Headers(request.headers)
    headers.set('accept', 'application/json')
    const response = await originalFetch.call(this, url, {
      method: request.method,
      headers,
      body: request.body,
      duplex: 'half',
      signal,
      redirect: request.redirect,
      credentials: request.credentials,
      cache: request.cache,
      mode: request.mode,
      referrerPolicy: request.referrerPolicy,
    })
    if (!response.ok) return response
    const payload = await readBoundedJson(response, signal)
    if (!payload || !Array.isArray(payload.candidates) || payload.candidates.length === 0) {
      throw new Error('CASA Gemini synchronous response has no candidates')
    }
    const candidate = payload.candidates[0]
    if (!candidate.finishReason) throw new Error('CASA Gemini synchronous response has no terminal finish reason')
    for (const part of candidate.content?.parts ?? []) {
      if (part.functionCall && (typeof part.functionCall.name !== 'string'
        || !part.functionCall.name.trim()
        || part.functionCall.args === null
        || (part.functionCall.args !== undefined && (typeof part.functionCall.args !== 'object' || Array.isArray(part.functionCall.args))))) {
        throw new Error('CASA Gemini synchronous response has an invalid function call')
      }
    }
    const outputHeaders = new Headers(response.headers)
    for (const name of ['content-length', 'content-encoding', 'transfer-encoding']) outputHeaders.delete(name)
    outputHeaders.set('content-type', 'text/event-stream; charset=utf-8')
    onConverted?.()
    // One complete event, not simulated token streaming; no extra paid request.
    return new Response(`data: ${JSON.stringify(payload)}\n\n`, {
      status: response.status,
      statusText: response.statusText,
      headers: outputHeaders,
    })
  }
  fetchObject.fetch = wrappedFetch
  return () => {
    active = false
    if (fetchObject.fetch === wrappedFetch) fetchObject.fetch = originalFetch
  }
}

export async function* withNativeTransport(factory) {
  const iterator = scope.run(true, () => factory()[Symbol.asyncIterator]())
  let completed = false
  try {
    while (true) {
      const item = await scope.run(true, () => iterator.next())
      if (item.done) { completed = true; return }
      yield item.value
    }
  } finally {
    if (!completed && iterator.return) await scope.run(true, () => iterator.return())
  }
}
