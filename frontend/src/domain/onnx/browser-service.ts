import type { Detection, DetectionOptions, DetectionService } from '../detection'
import type { WorkerRequest, WorkerResponse } from './messages'

type Pending = {
  resolve: (detections: Detection[]) => void; reject: (reason: unknown) => void
  cleanup: () => void; options: DetectionOptions; started: number
}

export class OnnxDetectionService implements DetectionService {
  private worker?: Worker
  private requests = new Map<number, Pending>()
  private nextId = 0
  private idle?: number

  private send(message: WorkerRequest) { this.worker?.postMessage(message) }

  private settle(id: number) {
    const request = this.requests.get(id)
    this.requests.delete(id)
    request?.cleanup()
    if (this.requests.size === 0) {
      window.clearTimeout(this.idle)
      this.idle = window.setTimeout(() => this.dispose(), 120_000)
    }
    return request
  }

  dispose() {
    window.clearTimeout(this.idle)
    this.worker?.terminate()
    this.worker = undefined
    for (const request of this.requests.values()) {
      request.cleanup()
      request.reject(new Error('The browser inference worker stopped. Try again.'))
    }
    this.requests.clear()
  }

  private start() {
    if (this.worker) return
    this.worker = new Worker(new URL('./inference.worker.ts', import.meta.url), { type: 'module' })
    this.worker.addEventListener('message', ({ data }: MessageEvent<WorkerResponse>) => {
      if (data.kind === 'progress') {
        this.requests.get(data.id)?.options.onStage?.(data.stage)
        return
      }
      const request = this.settle(data.id)
      if (data.kind === 'error') request?.reject(new Error(data.message))
      else if (request) {
        request.options.onTimings?.({ ...data.timings, totalMs: performance.now() - request.started })
        request.resolve(data.detections)
      }
    })
    this.worker.addEventListener('error', () => this.dispose(), { once: true })
    this.worker.addEventListener('messageerror', () => this.dispose(), { once: true })
  }

  async detect(image: File | URL, options: DetectionOptions): Promise<Detection[]> {
    const { signal } = options
    signal?.throwIfAborted()
    if (image instanceof URL && image.origin !== window.location.origin) {
      throw new Error('Choose a local file or a KostMate sample image.')
    }
    const started = performance.now()
    options.onStage?.('starting')
    this.start()
    window.clearTimeout(this.idle)
    const id = ++this.nextId
    const root = new URL(import.meta.env.BASE_URL, window.location.origin)
    return new Promise<Detection[]>((resolve, reject) => {
      const cancel = () => {
        this.send({ kind: 'cancel', id })
        this.settle(id)?.reject(signal?.reason)
      }
      this.requests.set(id, { started, resolve, reject, options,
        cleanup: () => signal?.removeEventListener('abort', cancel) })
      signal?.addEventListener('abort', cancel, { once: true })
      try {
        this.send({ kind: 'scan', id, image: image instanceof URL ? image.href : image,
          model: new URL('models/kostmate-yolo26n.onnx', root).href,
          metadata: new URL('models/kostmate-yolo26n.metadata.json', root).href,
          preferGpu: import.meta.env.VITE_KOSTMATE_WEBGPU === '1',
          minimumConfidence: options.minimumConfidence })
      } catch (error) { this.settle(id)?.reject(error) }
    })
  }
}

export const browserDetection = new OnnxDetectionService()
if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', (event) => { if (!event.persisted) browserDetection.dispose() })
}
