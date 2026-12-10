import { describe, expect, it } from 'vitest'
import { correctDetection, detectionDraft } from '../src/domain/detection'
import { addInventory, emptyState } from '../src/domain/inventory'
import { input, modelClasses, output, parseDetections, verifyMetadata } from '../src/domain/onnx/contract'
import { letterboxRgb, letterboxTransform } from '../src/domain/onnx/preprocess'

const shape = [1, 1000, 6]
const plane = 640 * 640

describe('model interface', () => {
  it('checks the complete class mapping and verified tensor metadata', () => {
    const meta = {
      sha256: 'a'.repeat(64), size_bytes: 20, opset: 17, inputs: [input], outputs: [output],
      classes: [...modelClasses], postprocessing: 'end_to_end_no_external_nms',
      graph_has_topk: true, graph_has_nms: false,
    }
    expect(verifyMetadata(meta)).toEqual({ sha256: meta.sha256, size_bytes: 20 })
    expect(() => verifyMetadata({ ...meta, classes: [...modelClasses].reverse() })).toThrow('metadata')
    expect(() => verifyMetadata({ ...meta, outputs: [{ ...output, shape: [1, 6, 1000] }] })).toThrow('metadata')
  })

  it('filter scores and invalid coordinates, classes, and padding-only detections', () => {
    const data = new Float32Array(6000)
    data.set([
      0, 160, 320, 320, .25, 0,
      320, 320, 640, 480, .8, 11,
      0, 160, 320, 320, .24, 1,
      0, 160, 320, 320, .99, 12,
      0, 160, 320, 320, .99, 1.5,
      320, 320, 100, 480, .99, 2,
      0, 0, 100, 100, .99, 2,
      Infinity, 160, 320, 320, .97, 0,
      0, 160, 320, 320, 2, 1,
    ])
    const records = parseDetections(data, shape, letterboxTransform(800, 400))
    expect(records.map((item) => [item.detectedClass, item.category, item.bounds])).toEqual([
      ['apple', 'pantry', { x: 0, y: 0, width: .5, height: .5 }],
      ['toothbrush', 'essentials', { x: .5, y: .5, width: .5, height: .5 }],
    ])
    expect(parseDetections(data, shape, letterboxTransform(800, 400), .9)).toEqual([])
    expect(() => parseDetections(data, [1, 6, 1000], letterboxTransform(800, 400))).toThrow('tensor')
  })

  it('clips boxes after undoing portrait padding and preserves corrected and manual provenance', () => {
    const data = new Float32Array(6000)
    data.set([152, -8, 360, 648, .75, 4])
    const [record] = parseDetections(data, shape, letterboxTransform(400, 800))
    expect(record.bounds).toEqual({ x: 0, y: 0, width: .625, height: 1 })
    const corrected = correctDetection(record, { detectedClass: 'sunscreen', quantity: 2 })
    const items = addInventory(emptyState(), [detectionDraft(corrected), detectionDraft({
      id: 'manual', name: 'Towel', category: 'other', quantity: 1, source: 'manual',
    })]).inventory
    expect(items[0]).toMatchObject({ detectedClass: 'sunscreen', detectionOrigin: 'onnx_corrected',
      originalDetectedClass: 'lipstick', modelConfidence: .75, quantity: 2, expiryKind: 'unknown' })
    expect(items[0].expiresOn).toBeUndefined()
    expect(items[1].detectionOrigin).toBe('manual')
  })
})

describe('letterbox preprocessing', () => {
  it('handles portrait and landscape with Python round-half-even and odd padding', () => {
    expect(letterboxTransform(800, 400)).toMatchObject({ resizedWidth: 640, resizedHeight: 320, left: 0, top: 160 })
    expect(letterboxTransform(400, 800)).toMatchObject({ resizedWidth: 320, resizedHeight: 640, left: 160, top: 0 })
    expect(letterboxTransform(256, 101)).toMatchObject({ resizedWidth: 640, resizedHeight: 252, top: 194 })
    expect(letterboxTransform(128, 51)).toMatchObject({ resizedHeight: 255, top: 192 })
  })

  it('writes normalized RGB planes with pad 114 and no square stretch', () => {
    const { data, transform } = letterboxRgb(new Uint8ClampedArray([255, 0, 128, 255, 255, 0, 128, 255]), 2, 1)
    expect(data).toBeInstanceOf(Float32Array)
    expect(data.length).toBe(1 * 3 * 640 * 640)
    expect(data[0]).toBeCloseTo(114 / 255, 7)
    const first = transform.top * 640
    expect(data[first]).toBe(1)
    expect(data[first + plane]).toBe(0)
    expect(data[first + 2 * plane]).toBeCloseTo(128 / 255, 7)
    expect(letterboxTransform(640, 640)).toMatchObject({ scale: 1, left: 0, top: 0 })
  })
})
