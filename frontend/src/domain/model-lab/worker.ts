import { output, sameTensor, type Transform } from '../onnx/contract'
import { decodePhoto } from '../onnx/preprocess'
import { createSession, run } from '../onnx/runtime'
import { loadModel, sha256, type LabModel, type ModelId } from './models'

export type LabRequest = { image: Blob; models: LabModel[]; capture?: boolean }
export type Prediction = {
  id: ModelId
  sha256: string
  checkpointSha256?: string
  sizeBytes: number
  loadingMs: number
  firstInferenceMs: number
  inferenceMs: number
  raw: Float32Array
}
export type LabResponse =
  | { kind: 'prepared'; imageSha256: string; transform: Transform; preprocessingMs: number; tensor?: Float32Array }
  | { kind: 'progress'; id: ModelId; stage: string }
  | { kind: 'prediction'; result: Prediction }
  | { kind: 'sessionReleased'; id: ModelId }
  | { kind: 'error'; message: string; id?: ModelId }
  | { kind: 'done' }

const scope = self as unknown as {
  postMessage: (message: LabResponse, transfer?: Transferable[]) => void
  onmessage: (event: MessageEvent<LabRequest>) => void
}

async function compare({ image, models, capture }: LabRequest) {
  const imageSha256 = await sha256(await image.arrayBuffer())
  const start = performance.now()
  const { data, transform } = await decodePhoto(image)
  const preprocessingMs = performance.now() - start
  const tensor = capture ? data.slice() : undefined
  scope.postMessage({ kind: 'prepared', imageSha256, transform, preprocessingMs, tensor }, tensor ? [tensor.buffer] : [])

  for (const model of models) {
    try {
      scope.postMessage({ kind: 'progress', id: model.id, stage: 'Loading and verifying' })
      const loadStart = performance.now()
      const { bytes, metadata } = await loadModel(model)
      const { session, ort, provider } = await createSession(bytes, 'wasm')
      const loadingMs = performance.now() - loadStart
      try {
        scope.postMessage({ kind: 'progress', id: model.id, stage: 'Running inference' })
        const state = { session, ort, provider, bytes }
        let started = performance.now()
        await run(state, data)
        const firstInferenceMs = performance.now() - started
        started = performance.now()
        const result = await run(state, data)
        const inferenceMs = performance.now() - started
        if (!sameTensor({ ...output, shape: result.shape }, output)) throw new Error('Unexpected output shape.')
        const prediction = { id: model.id, sha256: metadata.sha256, checkpointSha256: model.local?.checkpointSha256,
          sizeBytes: metadata.size_bytes, loadingMs, firstInferenceMs, inferenceMs, raw: result.data }
        scope.postMessage({ kind: 'prediction', result: prediction }, [result.data.buffer])
      } finally {
        await session.release()
        if (capture) scope.postMessage({ kind: 'sessionReleased', id: model.id })
      }
    } catch (error) {
      scope.postMessage({ kind: 'error', id: model.id, message: error instanceof Error ? error.message : 'Model failed.' })
    }
  }
}

scope.onmessage = ({ data }) => {
  void compare(data).catch(error => {
    scope.postMessage({ kind: 'error', message: error instanceof Error ? error.message : 'Image preparation failed.' })
  }).finally(() => scope.postMessage({ kind: 'done' }))
}
