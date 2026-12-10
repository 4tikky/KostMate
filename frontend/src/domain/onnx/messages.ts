import type { Detection, ScanStage, ScanTimings } from '../detection'

export type WorkerRequest =
  | { kind: 'scan'; id: number; image: Blob | string; model: string; metadata: string; preferGpu: boolean; minimumConfidence?: number }
  | { kind: 'cancel'; id: number }
export type WorkerResponse =
  | { kind: 'progress'; id: number; stage: ScanStage }
  | { kind: 'result'; id: number; detections: Detection[]; timings: ScanTimings }
  | { kind: 'error'; id: number; message: string }
