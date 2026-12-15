import type { InferenceSession, Tensor } from 'onnxruntime-web'
import { input, output, sameTensor } from './contract'

type Ort = typeof import('onnxruntime-web/wasm')
export type SessionState = { ort: Ort; session: InferenceSession; provider: 'webgpu' | 'wasm'; bytes: ArrayBuffer }

function checkSession(session: InferenceSession) {
  function check(values: readonly InferenceSession.ValueMetadata[], expected: typeof input) {
    if (values.length !== 1) return false
    const tensor = values[0]
    return tensor.isTensor && tensor.type === 'float32'
      && sameTensor({ name: tensor.name, shape: tensor.shape, dtype: 'tensor(float)' }, expected)
  }
  if (!check(session.inputMetadata, input) || !check(session.outputMetadata, output)) {
    throw new Error('Runtime tensor metadata does not match the verified KostMate model.')
  }
}

export async function createSession(bytes: ArrayBuffer, provider: 'webgpu' | 'wasm'): Promise<SessionState> {
  const [ort, moduleAsset, wasmAsset] = await (provider === 'webgpu'
    ? Promise.all([
        import('onnxruntime-web/webgpu'),
        import('onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url'),
        import('onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url'),
      ])
    : Promise.all([
        import('onnxruntime-web/wasm'),
        import('onnxruntime-web/ort-wasm-simd-threaded.mjs?url'),
        import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url'),
      ]))
  ort.env.wasm.numThreads = 1
  ort.env.wasm.proxy = false
  ort.env.wasm.wasmPaths = {
    mjs: new URL(moduleAsset.default, self.location.origin).href,
    wasm: new URL(wasmAsset.default, self.location.origin).href,
  }
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [provider] })
  try { checkSession(session) }
  catch (error) { await session.release(); throw error }
  return { ort, session, provider, bytes }
}

export async function run(state: SessionState, data: Float32Array) {
  const tensor = new state.ort.Tensor('float32', data, input.shape)
  let values: InferenceSession.ReturnType | undefined
  try {
    values = await state.session.run({ [input.name]: tensor })
    const result: Tensor | undefined = values[output.name]
    if (!result || result.type !== 'float32' || !(result.data instanceof Float32Array)) {
      throw new Error('The model did not return the expected FP32 detections.')
    }
    return { data: new Float32Array(result.data), shape: result.dims }
  } finally {
    tensor.dispose()
    Object.values(values ?? {}).forEach((value) => value.dispose())
  }
}
