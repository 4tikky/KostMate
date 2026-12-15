import { modelClasses, output, parseDetections, type Transform } from '../onnx/contract'
import { csv, evaluate, type Evidence } from './evaluation'
import type { Prediction } from './worker'

export function summarize(prediction: Prediction, transform: Transform, threshold: number, evidence?: Evidence) {
  const { raw, ...model } = prediction
  const start = performance.now()
  const detections = parseDetections(raw, output.shape, transform, threshold)
  const postprocessingMs = performance.now() - start
  const counts = Object.fromEntries(modelClasses.map(name =>
    [name, detections.filter(detection => detection.detectedClass === name).length]))
  return { ...model, postprocessingMs, detectionCount: detections.length, counts, detections,
    evaluation: evidence ? evaluate(detections, evidence) : undefined }
}

type Comparison = {
  image: { name: string; sha256: string; width: number; height: number; source?: string }
  confidence: number; preprocessingMs: number; evidence?: Evidence
  models: ReturnType<typeof summarize>[]
  errors: Partial<Record<string, string>>
}

export function comparisonCsv(report: Comparison) {
  const rows: (string | number | undefined)[][] = [[
    'image_name', 'image_sha256', 'source', 'scope', 'confidence_threshold', 'model', 'model_sha256',
    'size_bytes', 'load_ms', 'preprocess_ms', 'first_inference_ms', 'warm_inference_ms', 'postprocess_ms', 'detection_count',
    'outcome', 'predicted_class', 'confidence', 'x', 'y', 'width', 'height', 'expected_class',
    'expected_x', 'expected_y', 'expected_width', 'expected_height', 'iou', 'error',
  ]]
  const image = [report.image.name, report.image.sha256, report.image.source, report.evidence?.scope, report.confidence]
  for (const model of report.models) {
    const prefix = [...image, model.id, model.sha256, model.sizeBytes, model.loadingMs, report.preprocessingMs,
      model.firstInferenceMs, model.inferenceMs, model.postprocessingMs, model.detectionCount]
    const result = model.evaluation
    model.detections.forEach((detection, index) => {
      const correct = result?.correct.find(pair => pair.predictedIndex === index)
      const wrong = result?.incorrectClass.find(pair => pair.predictedIndex === index)
      const pair = correct ?? wrong
      const expected = pair && report.evidence?.boxes[pair.expectedIndex]
      const { x, y, width, height } = detection.bounds!
      rows.push([...prefix, correct ? 'correct' : wrong ? 'incorrect_class' : result ? 'false_positive' : 'prediction',
        detection.detectedClass, detection.confidence, x, y, width, height,
        expected && modelClasses[expected.classId], expected?.bounds.x, expected?.bounds.y,
        expected?.bounds.width, expected?.bounds.height, pair?.iou])
    })
    result?.falseNegatives.forEach(index => {
      const { classId, bounds } = report.evidence!.boxes[index]
      rows.push([...prefix, 'false_negative', '', '', '', '', '', '', modelClasses[classId],
        bounds.x, bounds.y, bounds.width, bounds.height])
    })
    if (!model.detectionCount && !result?.falseNegatives.length) rows.push([...prefix, 'no_detections'])
  }
  for (const [model, error] of Object.entries(report.errors)) {
    rows.push([...image, model, ...Array(8).fill(''), 'error', ...Array(11).fill(''), error])
  }
  return csv(rows)
}
