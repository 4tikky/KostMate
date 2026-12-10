import { detectable, titleCase } from '../inventory'
import type { Detection } from '../detection'

export const modelClasses = [
  'apple', 'banana', 'bread', 'egg', 'lipstick', 'milk', 'moisturizer',
  'rice', 'serum', 'shampoo', 'sunscreen', 'toothbrush',
] as const satisfies readonly (keyof typeof detectable)[]

export const input = { name: 'images', shape: [1, 3, 640, 640], dtype: 'tensor(float)' }
export const output = { name: 'output0', shape: [1, 1000, 6], dtype: 'tensor(float)' }
export const initialConfidence = .25
export const minimumReviewConfidence = .05

export type Transform = {
  scale: number; left: number; top: number; width: number; height: number
  resizedWidth: number; resizedHeight: number
}
export type ModelMetadata = { sha256: string; size_bytes: number }
type TensorDetails = { name: string; shape: readonly unknown[]; dtype: string }

export function sameTensor(actual: unknown, expected: TensorDetails) {
  const tensor = actual as Partial<TensorDetails> | null
  return Boolean(tensor && tensor.name === expected.name && tensor.dtype === expected.dtype
    && Array.isArray(tensor.shape) && tensor.shape.length === expected.shape.length
    && tensor.shape.every((dimension, index) => dimension === expected.shape[index]))
}

export function verifyMetadata(values: unknown): ModelMetadata {
  const data = values as (Partial<ModelMetadata> & {
    opset?: unknown; inputs?: unknown[]; outputs?: unknown[]; classes?: unknown[];
    postprocessing?: unknown; graph_has_topk?: unknown; graph_has_nms?: unknown
  }) | null
  if (!data || typeof data.sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(data.sha256)
      || typeof data.size_bytes !== 'number' || !Number.isSafeInteger(data.size_bytes) || data.size_bytes < 1
      || data.opset !== 17 || data.postprocessing !== 'end_to_end_no_external_nms'
      || data.graph_has_topk !== true || data.graph_has_nms !== false
      || !Array.isArray(data.inputs) || data.inputs.length !== 1 || !sameTensor(data.inputs[0], input)
      || !Array.isArray(data.outputs) || data.outputs.length !== 1 || !sameTensor(data.outputs[0], output)
      || !Array.isArray(data.classes) || data.classes.length !== modelClasses.length
      || !data.classes.every((value, i) => value === modelClasses[i])) {
    throw new Error('The model metadata does not match the verified KostMate YOLO26n contract.')
  }
  return { sha256: data.sha256, size_bytes: data.size_bytes }
}

const clip = (value: number, max: number) => Math.min(max, Math.max(0, value))

export function parseDetections(data: Float32Array, shape: readonly number[], transform: Transform, confidence = initialConfidence): Detection[] {
  if (!sameTensor({ name: output.name, shape, dtype: output.dtype }, output)
      || data.length !== output.shape[1] * output.shape[2]) {
    throw new Error('The model returned an unexpected detection tensor.')
  }
  if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
    throw new Error('Confidence threshold must be between zero and one.')
  }
  const cutoff = Math.fround(confidence)
  const records: Detection[] = []
  const { scale, left, top, width, height } = transform
  for (let i = 0; i < data.length; i += 6) {
    const [x1, y1, x2, y2, score, classId] = data.subarray(i, i + 6)
    if (!Number.isFinite(score) || cutoff > score || score < 0 || score > 1
        || !Number.isInteger(classId) || classId < 0 || classId >= modelClasses.length
        || ![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) continue
    const x = clip((x1 - left) / scale, width)
    const y = clip((y1 - top) / scale, height)
    const right = clip((x2 - left) / scale, width)
    const bottom = clip((y2 - top) / scale, height)
    if (right <= x || bottom <= y) continue
    const detectedClass = modelClasses[classId]
    records.push({
      id: `onnx-${i / 6}`, name: titleCase(detectedClass), category: detectable[detectedClass], quantity: 1,
      detectedClass, originalDetectedClass: detectedClass, confidence: score, source: 'onnx',
      bounds: { x: x / width, y: y / height, width: (right - x) / width, height: (bottom - y) / height },
    })
  }
  return records
}
