// Loaded only by the local diagnostic runner. The application never imports this module.
import * as ort from 'onnxruntime-web/wasm'
import moduleAsset from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'
import wasmAsset from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { browserDetection } from '../src/domain/onnx/browser-service'
import { input, output, parseDetections, verifyMetadata } from '../src/domain/onnx/contract'
import { decodePhoto } from '../src/domain/onnx/preprocess'

function encode(data: Float32Array) {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  let binary = ''
  for (let start = 0; start < bytes.length; start += 16384) {
    binary += String.fromCharCode(...bytes.subarray(start, start + 16384))
  }
  return btoa(binary)
}

let active: ReturnType<typeof start> | undefined
async function start() {
  const [graph, metadata] = await Promise.all([
    fetch('/models/kostmate-yolo26n.onnx'), fetch('/models/kostmate-yolo26n.metadata.json'),
  ])
  if (!graph.ok || !metadata.ok) throw new Error('Baseline model files unavailable.')
  const contract = verifyMetadata(await metadata.json())
  const bytes = await graph.arrayBuffer()
  const sha256 = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
    part => part.toString(16).padStart(2, '0')).join('')
  if (bytes.byteLength !== contract.size_bytes || sha256 !== contract.sha256) {
    throw new Error('Browser baseline model hash mismatch.')
  }
  ort.env.wasm.numThreads = 1
  ort.env.wasm.proxy = false
  ort.env.wasm.wasmPaths = { mjs: new URL(moduleAsset, location.origin).href, wasm: new URL(wasmAsset, location.origin).href }
  return { session: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }), sha256 }
}

export async function capture(path: string) {
  const image = new URL(path, location.origin)
  const response = await fetch(image)
  if (!response.ok) throw new Error('Diagnostic image unavailable.')
  const original = await response.blob()
  const imageSha256 = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await original.arrayBuffer())),
    part => part.toString(16).padStart(2, '0')).join('')
  const { session, sha256 } = await (active ??= start())
  const workerDetections = await browserDetection.detect(image, { minimumConfidence: .05 })
  const { data, transform } = await decodePhoto(original)
  const tensor = new ort.Tensor('float32', data, input.shape)
  let values: ort.InferenceSession.ReturnType = {}
  try {
    values = await session.run({ [input.name]: tensor })
    const result = values[output.name]
    if (!(result?.data instanceof Float32Array)) throw new Error('Unexpected output dtype.')
    const probeDetections = parseDetections(result.data, result.dims, transform, .05)
    if (JSON.stringify(workerDetections) !== JSON.stringify(probeDetections)) {
      throw new Error('Production worker and diagnostic browser session disagree.')
    }
    return { sha256, imageSha256, transform, inputShape: input.shape, outputShape: result.dims,
      detections: workerDetections, tensor: encode(data), output: encode(result.data) }
  } finally {
    tensor.dispose()
    Object.values(values).forEach(value => value.dispose())
  }
}
