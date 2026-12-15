import { describe, expect, it } from 'vitest'
import { parseDetections, output } from '../src/domain/onnx/contract'
import { csv, evaluate, groundTruth } from '../src/domain/model-lab/evaluation'
import { comparisonCsv, summarize } from '../src/domain/model-lab/report'
import { letterboxTransform } from '../src/domain/onnx/preprocess'

const sha = 'a'.repeat(64)
const transform = letterboxTransform(640, 640)
const bounds = { x: .25, y: .25, width: .25, height: .25 }

function detections() {
  const raw = new Float32Array(6000)
  raw.set([160, 160, 320, 320, .75, 0, 160, 160, 320, 320, .5, 0, 320, 320, 480, 480, .25, 5])
  return raw
}

describe('model lab', () => {
  it('requires an image hash match and supports explicitly reviewed hard negatives', () => {
    const evidence = { imageSha256: sha, source: 'Image credit', scope: 'external_candidate', boxes: [] }
    expect(groundTruth(evidence, sha).boxes).toEqual([])
    expect(() => groundTruth(evidence, 'b'.repeat(64))).toThrow(/SHA-256/)
    expect(() => groundTruth({ ...evidence, boxes: [{ classId: 12, bounds }] }, sha)).toThrow(/class ID/)
    expect(() => groundTruth({ ...evidence, boxes: [{ classId: 1, bounds: { ...bounds, width: 1 } }] }, sha)).toThrow(/area/)
  })

  it('matches each reviewed box once and records incorrect class, unmatched predictions and misses', () => {
    const predictions = parseDetections(detections(), output.shape, transform, .25)
    const result = evaluate(predictions, {
      imageSha256: sha, source: 'fixture', scope: 'diagnostic',
      boxes: [{ classId: 0, bounds }, { classId: 10, bounds: { ...bounds, x: .5, y: .5 } },
        { classId: 1, bounds: { ...bounds, x: 0, y: 0 } }],
    })
    expect(result.correct).toEqual([{ expectedIndex: 0, predictedIndex: 0, iou: 1 }])
    expect(result.incorrectClass).toEqual([{ expectedIndex: 1, predictedIndex: 2, iou: 1 }])
    expect(result.falsePositives).toEqual([1])
    expect(result.falseNegatives).toEqual([2])
  })

  it('refilters the original FP32 rows and records empty models in CSV', () => {
    const raw = detections()
    const prediction = { id: 'v1_baseline', sha256: sha, raw, sizeBytes: 10, loadingMs: 1,
      firstInferenceMs: 2, inferenceMs: 1 } as const
    expect(summarize(prediction, transform, .25).counts.apple).toBe(2)
    expect(summarize(prediction, transform, .50).detectionCount).toBe(2)
    const empty = summarize(prediction, transform, 1)
    expect(empty.detectionCount).toBe(0)
    const report = comparisonCsv({ models: [empty], image: { name: '=bad', sha256: sha, width: 640, height: 640 },
      confidence: 1, preprocessingMs: .5, errors: {} })
    expect(report).toContain('"no_detections"')
    expect(report).toContain('"\'=bad"')
    expect(csv([['a"b']])).toBe('"a""b"\r\n')
  })
})
