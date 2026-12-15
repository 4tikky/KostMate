import { output, parseDetections } from '../src/domain/onnx/contract'
import { v1, v2Models, readLocalModels } from '../src/domain/model-lab/models'
import type { LabRequest, LabResponse } from '../src/domain/model-lab/worker'

function encode(data: Float32Array) {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  let binary = ''
  for (let start = 0; start < bytes.length; start += 16384) {
    binary += String.fromCharCode(...bytes.subarray(start, start + 16384))
  }
  return btoa(binary)
}

export async function captureLab(path: string, hasV2: boolean) {
  const photo = await fetch(path)
  if (!photo.ok) throw new Error('Diagnostic image unavailable.')
  const image = await photo.blob()
  const models: LabRequest['models'] = [{ id: v1 }]
  if (hasV2) {
    const transfer = new DataTransfer()
    for (const name of ['model-lab-receipt.json', ...v2Models.map(model => model + '.onnx')]) {
      const response = await fetch('/__lab_model/' + name)
      if (!response.ok) throw new Error('Verified local package file unavailable: ' + name)
      transfer.items.add(new File([await response.blob()], name))
    }
    const verified = await readLocalModels(transfer.files)
    for (const id of v2Models) {
      if (!verified[id]) throw new Error('Verified model missing: ' + id)
      models.push(verified[id])
    }
  }
  const worker = new Worker(new URL('../src/domain/model-lab/worker.ts', import.meta.url), { type: 'module' })
  return new Promise<unknown>((resolve, reject) => {
    let prepared: Extract<LabResponse, { kind: 'prepared' }> | undefined
    const predictions: unknown[] = []
    const errors: Record<string, string> = {}
    const sessionEvents: { action: string; model: string }[] = []
    worker.onmessage = ({ data }: MessageEvent<LabResponse>) => {
      try {
        if (data.kind === 'prepared') prepared = data
        if (data.kind === 'error') errors[data.id ?? 'image'] = data.message
        if (data.kind === 'progress' && data.stage === 'Running inference') {
          sessionEvents.push({ action: 'run', model: data.id })
        }
        if (data.kind === 'sessionReleased') sessionEvents.push({ action: 'release', model: data.id })
        if (data.kind === 'prediction' && prepared) {
          const { raw, ...record } = data.result
          predictions.push({ ...record, output: encode(raw), detections: parseDetections(raw, output.shape, prepared.transform, .10) })
        }
        if (data.kind === 'done') {
          worker.terminate()
          if (!prepared?.tensor) throw new Error(errors.image ?? 'A controlled input tensor was not captured.')
          const { tensor, ...info } = prepared
          resolve({ ...info, tensor: encode(tensor), predictions, errors, sessionEvents })
        }
      } catch (error) { worker.terminate(); reject(error) }
    }
    worker.onerror = () => { worker.terminate(); reject(new Error('Lab browser worker failed.')) }
    worker.postMessage({ image, models, capture: true } satisfies LabRequest)
  })
}
