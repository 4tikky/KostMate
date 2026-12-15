import type { ScanStage, ScanTimings } from '../detection'
import { parseDetections, verifyMetadata } from './contract'
import { decodePhoto } from './preprocess'
import { createSession, run, type SessionState } from './runtime'
import type { WorkerRequest, WorkerResponse } from './messages'

const scope = self as unknown as {
  postMessage: (message: WorkerResponse) => void
  onmessage: (event: MessageEvent<WorkerRequest>) => void
}

const interrupted = new Set<number>()
const queued = new Set<number>()
let active: SessionState | undefined
let tail = Promise.resolve()

function progress(id: number, stage: ScanStage) {
  if (!interrupted.has(id)) scope.postMessage({ kind: 'progress', id, stage })
}

async function loadSession(request: Extract<WorkerRequest, { kind: 'scan' }>, timings: ScanTimings) {
  progress(request.id, 'downloading')
  const downloadStart = performance.now()
  let bytes: ArrayBuffer
  try {
    const metadataResponse = await fetch(request.metadata, { mode: 'same-origin', redirect: 'error' })
    if (!metadataResponse.ok) throw new Error('Model metadata is unavailable.')
    const meta = verifyMetadata(await metadataResponse.json())
    const modelResponse = await fetch(request.model, { mode: 'same-origin', redirect: 'error' })
    if (!modelResponse.ok) throw new Error('Model file is unavailable.')
    bytes = await modelResponse.arrayBuffer()
    timings.modelDownloadMs = performance.now() - downloadStart
    if (bytes.byteLength !== meta.size_bytes) throw new Error('Model file has the wrong size.')
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      (byte) => byte.toString(16).padStart(2, '0')).join('')
    if (hash !== meta.sha256) throw new Error('Model SHA-256 does not match its metadata.')
  } catch (error) {
    throw new Error(`KostMate model unavailable. ${error instanceof SyntaxError ? 'Verified metadata is missing.' : error instanceof Error ? error.message : 'Check the model files.'}`)
  }

  progress(request.id, 'initializing')
  const initStart = performance.now()
  try {
    if (request.preferGpu && 'gpu' in navigator) {
      try { return await createSession(bytes, 'webgpu') } catch { /* Load the independent CPU WASM runtime. */ }
    }
    return await createSession(bytes, 'wasm')
  } catch {
    throw new Error('The KostMate model could not initialize. Check browser WebAssembly support and try again.')
  } finally {
    timings.sessionInitMs = performance.now() - initStart
  }
}

async function scan(request: Extract<WorkerRequest, { kind: 'scan' }>) {
  const { id, image } = request
  if (interrupted.has(id)) return
  const started = performance.now()
  const timings: ScanTimings = {
    modelDownloadMs: 0, sessionInitMs: 0, preprocessingMs: 0, inferenceMs: 0,
    postprocessingMs: 0, totalMs: 0, cold: !active, provider: 'wasm',
  }
  active ??= await loadSession(request, timings)
  if (interrupted.has(id)) return

  progress(id, 'preprocessing')
  const preprocessStart = performance.now()
  let blob: Blob
  if (typeof image === 'string') {
    const response = await fetch(image, { mode: 'same-origin', redirect: 'error' })
    if (!response.ok) throw new Error('The sample image could not load.')
    blob = await response.blob()
  } else blob = image
  const { data, transform } = await decodePhoto(blob)
  timings.preprocessingMs = performance.now() - preprocessStart
  if (interrupted.has(id)) return

  progress(id, 'detecting')
  let inferenceStart = performance.now()
  let result
  try {
    result = await run(active, data)
  } catch {
    timings.inferenceMs = performance.now() - inferenceStart
    if (active.provider !== 'webgpu') throw new Error('Detection failed in this browser. Try a smaller image or reload.')
    const old = active
    active = undefined
    const fallbackStart = performance.now()
    progress(id, 'initializing')
    try {
      await old.session.release()
      active = await createSession(old.bytes, 'wasm')
    } catch { throw new Error('WebGPU detection failed and the WASM fallback could not start.') }
    timings.sessionInitMs += performance.now() - fallbackStart
    if (interrupted.has(id)) return
    progress(id, 'detecting')
    inferenceStart = performance.now()
    try { result = await run(active, data) }
    catch { throw new Error('Detection failed in this browser. Try a smaller image or reload.') }
  }
  timings.inferenceMs += performance.now() - inferenceStart
  timings.provider = active.provider
  if (interrupted.has(id)) return

  progress(id, 'postprocessing')
  const postprocessStart = performance.now()
  const detections = parseDetections(result.data, result.shape, transform, request.minimumConfidence)
  timings.postprocessingMs = performance.now() - postprocessStart
  timings.totalMs = performance.now() - started
  scope.postMessage({ kind: 'result', id, detections, timings })
}

scope.onmessage = ({ data: request }) => {
  if (request.kind === 'cancel') {
    if (queued.has(request.id)) interrupted.add(request.id)
    return
  }
  queued.add(request.id)
  tail = tail.then(async () => {
    try { await scan(request) }
    catch (error) {
      if (!interrupted.has(request.id)) {
        scope.postMessage({ kind: 'error', id: request.id,
          message: error instanceof Error ? error.message : 'Detection failed.' })
      }
    } finally {
      interrupted.delete(request.id)
      queued.delete(request.id)
    }
  })
}
