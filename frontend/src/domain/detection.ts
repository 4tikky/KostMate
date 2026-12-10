import { detectable, itemDraft, titleCase, type Category, type DetectedClass, type ItemDraft } from './inventory'

export type Bounds = { x: number; y: number; width: number; height: number }
export type Detection = {
  id: string; name: string; category: Category; quantity: number
  detectedClass?: DetectedClass; originalDetectedClass?: DetectedClass; confidence?: number; bounds?: Bounds; source?: ItemDraft['detectionOrigin']
}

export type ScanStage = 'starting' | 'downloading' | 'initializing' | 'preprocessing' | 'detecting' | 'postprocessing'
export type ScanTimings = {
  modelDownloadMs: number; sessionInitMs: number; preprocessingMs: number; inferenceMs: number
  postprocessingMs: number; totalMs: number; cold: boolean; provider: 'wasm' | 'webgpu'
}
export type DetectionOptions = {
  signal?: AbortSignal; minimumConfidence?: number; onStage?: (stage: ScanStage) => void; onTimings?: (timings: ScanTimings) => void
}
export interface DetectionService {
  detect(image: File | URL, options: DetectionOptions): Promise<Detection[]>
}

export function correctDetection(result: Detection, patch: Partial<Pick<Detection, 'name' | 'category' | 'quantity' | 'detectedClass'>>): Detection {
  const changed = Object.entries(patch).some(([key, value]) => result[key as keyof Detection] !== value)
  return { ...result, ...patch, source: changed && result.source === 'onnx' ? 'onnx_corrected' : result.source }
}

const fixtures: Array<[DetectedClass, number, Bounds]> = [
  ['apple', .97, { x: .23, y: .62, width: .22, height: .26 }],
  ['banana', .94, { x: .03, y: .51, width: .33, height: .30 }],
  ['milk', .91, { x: .42, y: .13, width: .22, height: .65 }],
  ['moisturizer', .82, { x: .73, y: .23, width: .17, height: .51 }],
]

export class SimulatedDetectionService implements DetectionService {
  async detect(_image: File | URL, { signal }: { signal?: AbortSignal }) {
    await new Promise<void>((resolve, reject) => {
      if (signal?.aborted) { reject(signal.reason); return }
      const cancel = () => { window.clearTimeout(timer); reject(signal?.reason) }
      const timer = window.setTimeout(() => { signal?.removeEventListener('abort', cancel); resolve() }, 550)
      signal?.addEventListener('abort', cancel, { once: true })
    })
    return fixtures.map(([detectedClass, confidence, bounds]) => ({
      id: crypto.randomUUID(), name: titleCase(detectedClass), detectedClass,
      category: detectable[detectedClass], quantity: 1, confidence, bounds: { ...bounds }, source: 'simulated' as const,
    }))
  }
}

export const reviewDetections = (results: Detection[], threshold: number) =>
  results.filter((entry) => entry.confidence === undefined || entry.confidence >= Math.fround(threshold))

export const detectionDraft = (result: Detection): ItemDraft => ({
  ...itemDraft(result.category), name: result.name, quantity: result.quantity, detectedClass: result.detectedClass, originalDetectedClass: result.originalDetectedClass,
  modelConfidence: result.originalDetectedClass ? result.confidence : undefined, detectionOrigin: result.source ?? 'manual',
})
