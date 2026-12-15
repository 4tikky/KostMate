import type { Detection } from '../detection'
import { modelClasses } from '../onnx/contract'

type Bounds = NonNullable<Detection['bounds']>
export type Box = { classId: number; bounds: Bounds }
export type Evidence = {
  imageSha256: string
  source: string
  scope: 'diagnostic' | 'historical' | 'external_candidate'
  boxes: Box[]
}

export function groundTruth(value: unknown, imageSha256: string): Evidence {
  const record = value as Evidence | null
  if (!record || !/^[a-f0-9]{64}$/.test(imageSha256) || record.imageSha256 !== imageSha256
    || typeof record.source !== 'string' || !record.source.trim() || record.source.length > 2048
    || !['diagnostic', 'historical', 'external_candidate'].includes(record.scope)
    || !Array.isArray(record.boxes) || record.boxes.length > 1000) {
    throw new Error('Annotation JSON must identify this image by SHA-256 and include its source, scope, and boxes.')
  }
  const boxes = record.boxes.map(box => {
    if (!box || !Number.isInteger(box.classId) || box.classId < 0 || box.classId >= modelClasses.length
      || !box.bounds) throw new Error('Each annotation needs a frozen class ID and normalized bounds.')
    const { x, y, width, height } = box.bounds
    if (![x, y, width, height].every(Number.isFinite) || x < 0 || y < 0 || width <= 0 || height <= 0
      || x + width > 1 + 1e-9 || y + height > 1 + 1e-9) {
      throw new Error('Annotation boxes must have positive area and stay inside the oriented image.')
    }
    return { classId: box.classId, bounds: { x, y, width, height } }
  })
  return { imageSha256, source: record.source.trim(), scope: record.scope, boxes }
}

export function iou(a: Bounds, b: Bounds) {
  const width = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x))
  const height = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y))
  const intersection = width * height
  return intersection / (a.width * a.height + b.width * b.height - intersection)
}

export const minimumIoU = .5

export function evaluate(predictions: Detection[], annotations: Evidence) {
  const matchedPredictions = new Set<number>()
  const matchedAnnotations = new Set<number>()
  function pair(sameClass: boolean) {
    const edges = predictions.map((prediction, predictedIndex) => matchedPredictions.has(predictedIndex) ? []
      : annotations.boxes.flatMap(({ classId, bounds }, expectedIndex) => {
        if (matchedAnnotations.has(expectedIndex)
          || (prediction.detectedClass === modelClasses[classId]) !== sameClass) return []
        const overlap = iou(prediction.bounds!, bounds)
        return overlap >= minimumIoU ? [{ expectedIndex, iou: overlap }] : []
      }).sort((a, b) => b.iou - a.iou))
    // Find a maximum one-to-one matching before considering class confusions.
    const assigned = new Map<number, number>()
    function assign(predictedIndex: number, visited: Set<number>): boolean {
      for (const edge of edges[predictedIndex]) {
        if (visited.has(edge.expectedIndex)) continue
        visited.add(edge.expectedIndex)
        const previous = assigned.get(edge.expectedIndex)
        if (previous === undefined || assign(previous, visited)) {
          assigned.set(edge.expectedIndex, predictedIndex)
          return true
        }
      }
      return false
    }
    edges.forEach((_, index) => { assign(index, new Set()) })
    return Array.from(assigned, ([expectedIndex, predictedIndex]) => {
      matchedAnnotations.add(expectedIndex)
      matchedPredictions.add(predictedIndex)
      return { expectedIndex, predictedIndex,
        iou: iou(predictions[predictedIndex].bounds!, annotations.boxes[expectedIndex].bounds) }
    })
  }
  const correct = pair(true)
  const incorrectClass = pair(false)
  return {
    minimumIoU, correct, incorrectClass,
    falsePositives: predictions.map((_, index) => index).filter(index => !matchedPredictions.has(index)),
    falseNegatives: annotations.boxes.map((_, index) => index).filter(index => !matchedAnnotations.has(index)),
  }
}

export function csv(rows: (string | number | undefined)[][]) {
  return rows.map(row => row.map(value => {
    const text = String(value ?? '')
    const safe = typeof value === 'string' && /^\s*[=@+\-\t\r\n]/.test(text) ? "'" + text : text
    return '"' + safe.replaceAll('"', '""') + '"'
  }).join(',')).join('\r\n') + '\r\n'
}
