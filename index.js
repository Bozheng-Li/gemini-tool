import { installNativeTransport, withNativeTransport } from './native-transport.js'

const TOOL_NAME_MISSING = 'Gemini streamed a nameless tool-call block without an unambiguous matching call ID; the response was blocked instead of guessing which tool should receive its arguments.'
const TOOL_ARGUMENTS_INVALID = 'Gemini streamed a tool call with arguments that are not a JSON object; the call was blocked before tool dispatch.'
const TOOL_CALL_INCOMPLETE = 'Gemini streamed an incomplete tool-call block; the call was blocked before tool dispatch.'
const TOOL_INDEX_REPLAY_AMBIGUOUS = 'Gemini reused a block index while returning provider replay state; the response was blocked because replay signatures could not be mapped unambiguously.'
const TOOL_REPLAY_BLOCK_MISSING = 'Gemini provider replay state is missing a required source block entry; the response was blocked instead of dropping replay metadata.'
const TOOL_STREAM_FINISH_MISSING = 'Gemini tool-call stream ended without a terminal finish chunk; the response was blocked as incomplete.'

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function defineOwn(target, key, value) {
  Object.defineProperty(target, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true,
  })
}

function mergeArguments(previous, next) {
  const merged = {}
  for (const [key, value] of Object.entries(previous)) defineOwn(merged, key, value)
  for (const [key, value] of Object.entries(next)) {
    const previousValue = Object.prototype.hasOwnProperty.call(merged, key) ? merged[key] : undefined
    defineOwn(merged, key, isPlainObject(previousValue) && isPlainObject(value)
      ? mergeArguments(previousValue, value)
      : value)
  }
  return merged
}

function parseArguments(raw) {
  if (raw === '') return {}
  let value
  try {
    value = JSON.parse(raw)
  } catch {
    return undefined
  }
  return isPlainObject(value) ? value : undefined
}

function geminiRoute(options) {
  const route = `${options?.provider ?? ''} ${options?.model ?? ''}`
  return /(?:gemini|google)/i.test(route)
}

function makeCallChunks(call, index) {
  const args = JSON.stringify(call.arguments)
  return [
    { type: 'block-start', index, blockType: 'tool-call' },
    { type: 'tool-call-delta', index, id: call.id, name: call.name, argumentsDelta: args },
    { type: 'block-end', index, block: { type: 'tool-call', id: call.id, name: call.name, arguments: args } },
  ]
}

function malformedRun(run) {
  if (!run) return undefined
  if (run.error) return run.error
  if (run.orphans > 0) return TOOL_NAME_MISSING
  return undefined
}

function failureChunk(reason) {
  return {
    type: 'finish',
    reason: { kind: 'error', failure: { code: 'MALFORMED_RESPONSE', message: reason } },
  }
}

function originalFailure(chunk) {
  return chunk?.reason?.kind === 'error' || chunk?.reason?.kind === 'aborted'
}

function isBlockChunk(chunk) {
  return chunk?.type === 'block-start'
    || chunk?.type === 'block-end'
    || chunk?.type === 'text-delta'
    || chunk?.type === 'reasoning-delta'
    || chunk?.type === 'tool-call-delta'
}

function remapBlockChunk(chunk, index) {
  return chunk.index === index ? chunk : { ...chunk, index }
}

function remapReplayState(chunk, sourceIndices) {
  const state = chunk.replayState
  if (!state || !Array.isArray(state.blocks)) return chunk
  const blocks = []
  for (const sourceIndex of sourceIndices) {
    if (!Number.isSafeInteger(sourceIndex)
      || sourceIndex < 0
      || sourceIndex >= state.blocks.length
      || !Object.prototype.hasOwnProperty.call(state.blocks, sourceIndex)
      || state.blocks[sourceIndex] === undefined) return undefined
    blocks.push(state.blocks[sourceIndex])
  }
  return { ...chunk, replayState: { ...state, blocks } }
}

function malformedHistory(options) {
  let malformed = 0
  for (const message of options?.messages ?? []) {
    if (message?.role !== 'assistant' || !Array.isArray(message.content)) continue
    for (const block of message.content) {
      if (block?.type !== 'tool-call') continue
      const name = typeof block.name === 'string' ? block.name.trim() : ''
      const args = typeof block.arguments === 'string' ? parseArguments(block.arguments) : undefined
      if (!name || args === undefined) malformed++
    }
  }
  if (malformed === 0) return undefined
  return `This Gemini conversation history contains ${malformed} malformed assistant tool call(s) without a valid function name and JSON object arguments. They were saved before the compatibility repair and cannot be rewritten safely. Start a new conversation to continue; this request was blocked before being sent to Google.`
}

function rejectedHistoryStream(message) {
  return (async function* () { yield failureChunk(message) })()
}

/**
 * Normalize Gemini tool-call blocks before DSH's index-keyed BlockAssembler.
 * Reused indexes on distinct blocks receive fresh output indexes. An unnamed
 * argument block is merged only when its non-empty call ID exactly matches the
 * previous named call; otherwise the response fails closed.
 */
export async function* normalizeGeminiToolCallStream(source, onMalformed) {
  let pending
  let run
  let rejected
  let syntheticId = 0
  let toolCallObserved = false
  const sourceIndices = []
  const firstOutputBySource = new Map()
  const activeOutputBySource = new Map()
  const duplicateOutputSources = new Set()
  const seenInputSources = new Set()
  const duplicateInputSources = new Set()
  const ids = new Set()

  const noteInputSource = (sourceIndex) => {
    if (seenInputSources.has(sourceIndex)) duplicateInputSources.add(sourceIndex)
    else seenInputSources.add(sourceIndex)
  }

  const allocateOutputIndex = (sourceIndex) => {
    const outputIndex = sourceIndices.length
    if (firstOutputBySource.has(sourceIndex)) duplicateOutputSources.add(sourceIndex)
    else firstOutputBySource.set(sourceIndex, outputIndex)
    sourceIndices[outputIndex] = sourceIndex
    return outputIndex
  }

  const mapIndex = (sourceIndex) => activeOutputBySource.get(sourceIndex)
    ?? firstOutputBySource.get(sourceIndex)
    ?? allocateOutputIndex(sourceIndex)

  const remapBlock = (chunk) => {
    if (chunk.type === 'block-start') {
      noteInputSource(chunk.index)
      if (activeOutputBySource.has(chunk.index)) {
        run ??= { calls: [], orphans: 0 }
        run.error = TOOL_CALL_INCOMPLETE
        return remapBlockChunk(chunk, activeOutputBySource.get(chunk.index))
      }
      const index = allocateOutputIndex(chunk.index)
      activeOutputBySource.set(chunk.index, index)
      return remapBlockChunk(chunk, index)
    }
    if (chunk.type === 'block-end') {
      const activeIndex = activeOutputBySource.get(chunk.index)
      if (activeIndex !== undefined) {
        activeOutputBySource.delete(chunk.index)
        return remapBlockChunk(chunk, activeIndex)
      }
      run ??= { calls: [], orphans: 0 }
      run.error = TOOL_CALL_INCOMPLETE
      return remapBlockChunk(chunk, mapIndex(chunk.index))
    }
    return remapBlockChunk(chunk, mapIndex(chunk.index))
  }

  const hasDuplicateOutputIndex = (extraSources = []) => {
    if (duplicateOutputSources.size > 0 || duplicateInputSources.size > 0) return true
    const seen = new Set(sourceIndices)
    for (const sourceIndex of extraSources) {
      if (seen.has(sourceIndex)) return true
      seen.add(sourceIndex)
    }
    return false
  }

  const hasMissingReplayBlock = (blocks, extraSources = []) => {
    if (!Array.isArray(blocks)) return false
    return [...sourceIndices, ...extraSources].some((sourceIndex) => !Number.isSafeInteger(sourceIndex)
      || sourceIndex < 0
      || sourceIndex >= blocks.length
      || !Object.prototype.hasOwnProperty.call(blocks, sourceIndex)
      || blocks[sourceIndex] === undefined)
  }

  const flushRun = () => {
    if (!run) return []
    const error = malformedRun(run)
    const chunks = []
    if (error) {
      rejected ??= error
      onMalformed?.(error)
    } else {
      for (const call of run.calls) {
        const index = allocateOutputIndex(call.sourceIndex)
        chunks.push(...makeCallChunks(call, index))
      }
    }
    run = undefined
    return chunks
  }

  for await (const chunk of source) {
    if (rejected !== undefined) {
      if (chunk.type === 'finish') {
        yield originalFailure(chunk) ? chunk : failureChunk(rejected)
        return
      }
      if (chunk.type === 'usage') {
        yield chunk
        continue
      }
      if (chunk.type === 'block-start' && chunk.blockType === 'tool-call') continue
      if (chunk.type === 'tool-call-delta' || (chunk.type === 'block-end' && chunk.block?.type === 'tool-call')) continue
      if (isBlockChunk(chunk)) yield remapBlock(chunk)
      else yield chunk
      continue
    }

    if (pending !== undefined) {
      if (chunk.type === 'block-end' && chunk.index === pending.index) {
        const block = chunk.block
        if (block?.type !== 'tool-call') {
          run ??= { calls: [], orphans: 0 }
          run.error = TOOL_CALL_INCOMPLETE
        } else {
          const name = typeof block.name === 'string' ? block.name.trim() : ''
          const args = typeof block.arguments === 'string' ? parseArguments(block.arguments) : undefined
          run ??= { calls: [], orphans: 0 }
          if (args === undefined) {
            run.error = TOOL_ARGUMENTS_INVALID
          } else if (name) {
            const sourceId = typeof block.id === 'string' ? block.id.trim() : ''
            let id = sourceId
            if (!id || ids.has(id)) {
              do { id = `gemini-call-${pending.index}-${++syntheticId}` } while (ids.has(id))
            }
            ids.add(id)
            run.calls.push({ sourceIndex: pending.index, id, name, arguments: args })
          } else {
            const sourceId = typeof block.id === 'string' ? block.id.trim() : ''
            const last = run.calls.at(-1)
            if (sourceId && last && sourceId === last.id) {
              last.arguments = mergeArguments(last.arguments, args)
            } else {
              run.orphans++
            }
          }
        }
        pending = undefined
        continue
      }
      if (chunk.type === 'tool-call-delta' && chunk.index === pending.index) continue
      if (chunk.type === 'block-start' && chunk.index === pending.index && chunk.blockType === 'tool-call') {
        run ??= { calls: [], orphans: 0 }
        run.error = TOOL_CALL_INCOMPLETE
        continue
      }
      run ??= { calls: [], orphans: 0 }
      run.error = TOOL_CALL_INCOMPLETE
      pending = undefined
    }

    if (chunk.type === 'block-start' && chunk.blockType === 'tool-call') {
      toolCallObserved = true
      noteInputSource(chunk.index)
      if (activeOutputBySource.has(chunk.index)) {
        run ??= { calls: [], orphans: 0 }
        run.error = TOOL_CALL_INCOMPLETE
      }
      pending = { index: chunk.index }
      continue
    }

    if (chunk.type === 'tool-call-delta' || (chunk.type === 'block-end' && chunk.block?.type === 'tool-call')) {
      toolCallObserved = true
      run ??= { calls: [], orphans: 0 }
      run.error = TOOL_CALL_INCOMPLETE
      continue
    }

    if (chunk.type === 'finish') {
      if (originalFailure(chunk)) {
        // A provider error/abort did not produce a successful assistant turn;
        // discard buffered tool calls and preserve the provider's terminal error.
        run = undefined
        yield chunk
        return
      }
      const pendingSources = run?.calls.map((call) => call.sourceIndex) ?? []
      const replayBlocks = chunk.replayState?.blocks
      if (Array.isArray(replayBlocks) && hasDuplicateOutputIndex(pendingSources)) {
        run ??= { calls: [], orphans: 0 }
        run.error ??= TOOL_INDEX_REPLAY_AMBIGUOUS
      } else if (hasMissingReplayBlock(replayBlocks, pendingSources)) {
        run ??= { calls: [], orphans: 0 }
        run.error ??= TOOL_REPLAY_BLOCK_MISSING
      }
      const usages = run?.trailingUsage ?? []
      for (const output of flushRun()) yield output
      for (const usage of usages) yield usage
      if (rejected !== undefined) {
        yield failureChunk(rejected)
        return
      }
      const remappedFinish = remapReplayState(chunk, sourceIndices)
      if (remappedFinish === undefined) {
        onMalformed?.(TOOL_REPLAY_BLOCK_MISSING)
        yield failureChunk(TOOL_REPLAY_BLOCK_MISSING)
        return
      }
      yield remappedFinish
      return
    }

    // Keep usage after buffered call blocks, respecting usage-before-finish.
    if (chunk.type === 'usage' && run !== undefined) {
      run.trailingUsage ??= []
      run.trailingUsage.push(chunk)
      continue
    }

    // The first non-tool content block closes the immediately-adjacent call
    // run; flush it before this content to preserve transcript order.
    if (run !== undefined) {
      const usages = run.trailingUsage ?? []
      for (const output of flushRun()) yield output
      for (const usage of usages) yield usage
    }

    if (rejected !== undefined) {
      if (chunk.type === 'block-start' && chunk.blockType === 'tool-call') continue
      if (chunk.type === 'tool-call-delta' || (chunk.type === 'block-end' && chunk.block?.type === 'tool-call')) continue
      if (isBlockChunk(chunk)) yield remapBlock(chunk)
      else yield chunk
      continue
    }

    if (isBlockChunk(chunk)) yield remapBlock(chunk)
    else yield chunk
  }
  // DSH treats EOF without finish as a successful stop. A tool-bearing Gemini
  // stream therefore needs an explicit failure terminal before it can settle.
  if (rejected !== undefined) {
    yield failureChunk(rejected)
    return
  }
  const endError = pending !== undefined
    ? TOOL_CALL_INCOMPLETE
    : toolCallObserved ? malformedRun(run) ?? TOOL_STREAM_FINISH_MISSING : undefined
  if (endError !== undefined) {
    onMalformed?.(endError)
    yield failureChunk(endError)
  }
}

/**
 * Install a narrow llm/stream waterfall repair for routes named Google/Gemini.
 * Provider/model are routing metadata only; duplicate block indexes are
 * re-numbered, same-ID continuations may be coalesced, and ambiguous tool calls
 * are rejected without logging prompt text or arguments.
 */
export const inject = ['llm']

export function apply(ctx) {
  const disposeTransport = installNativeTransport()
  ctx.on('dispose', disposeTransport)
  return ctx.on('llm/stream', (options, next) => {
    if (!geminiRoute(options)) return next()
    const historyError = malformedHistory(options)
    if (historyError !== undefined) {
      ctx.logger?.warn?.(`Gemini tool-call compatibility blocked a request with malformed assistant history (${options.provider}/${options.model}).`)
      return rejectedHistoryStream(historyError)
    }
    return normalizeGeminiToolCallStream(withNativeTransport(next), (message) => {
      ctx.logger?.warn?.(`Gemini tool-call compatibility blocked a malformed response (${options.provider}/${options.model}): ${message}`)
    })
  })
}
