import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, FlaskConical } from 'lucide-react'
import { EmptyState, PageHeading } from '../components/ui'
import { initialConfidence } from '../domain/onnx/contract'
import { groundTruth, type Evidence } from '../domain/model-lab/evaluation'
import { modelIds, modelNames, readLocalModels, v1, type LabModel, type ModelId } from '../domain/model-lab/models'
import { comparisonCsv, summarize } from '../domain/model-lab/report'
import type { LabRequest, LabResponse, Prediction } from '../domain/model-lab/worker'
import './model-lab.css'

const presets = [.10, .15, .25, .50]
const milliseconds = (value: number) => value.toFixed(1) + ' ms'
type Prepared = Extract<LabResponse, { kind: 'prepared' }>
type Summary = ReturnType<typeof summarize>

function download(name: string, data: string, type: string) {
  const url = URL.createObjectURL(new Blob([data], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Photo({ url, title, result }: { url: string; title: string; result?: Summary }) {
  return <div className="lab-photo">
    <img src={url} alt={title} />
    {result?.detections.map(box => {
      const { x, y, width, height } = box.bounds!
      return <div key={box.id} className="lab-box" aria-hidden="true"
        style={{ left: x * 100 + '%', top: y * 100 + '%', width: width * 100 + '%', height: height * 100 + '%' }}>
        <span>{box.name} {(box.confidence! * 100).toFixed(1)}%</span>
      </div>
    })}
  </div>
}

export function ModelLab() {
  const [image, setImage] = useState<File>()
  const [preview, setPreview] = useState('')
  const [installed, setInstalled] = useState<Partial<Record<ModelId, LabModel>>>({})
  const [selection, setSelection] = useState<ModelId[]>([...modelIds])
  const [threshold, setThreshold] = useState(initialConfidence)
  const [prepared, setPrepared] = useState<Prepared>()
  const [predictions, setPredictions] = useState<Prediction[]>([])
  const [attempted, setAttempted] = useState<ModelId[]>([])
  const [errors, setErrors] = useState<Partial<Record<ModelId, string>>>({})
  const [issue, setIssue] = useState('')
  const [stage, setStage] = useState('')
  const [source, setSource] = useState('')
  const [evidence, setEvidence] = useState<Evidence>()
  const worker = useRef<Worker | undefined>(undefined)
  const summaries = useMemo(() => prepared
    ? predictions.map(result => summarize(result, prepared.transform, threshold, evidence)) : [],
    [predictions, prepared, threshold, evidence])

  useEffect(() => () => worker.current?.terminate(), [])
  useEffect(() => {
    if (!image) { setPreview(''); return }
    const url = URL.createObjectURL(image)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [image])

  function resetResults() {
    setPrepared(undefined)
    setPredictions([])
    setAttempted([])
    setErrors({})
  }

  function chooseImage(file?: File) {
    resetResults()
    setEvidence(undefined)
    setSource('')
    const supported = file && /^image\/(jpeg|png|webp)$/.test(file.type) && file.size <= 15 * 1024 * 1024
    setIssue(file && !supported ? 'Choose a JPG, PNG or WebP under 15 MB.' : '')
    setImage(supported ? file : undefined)
  }

  async function chooseModels(files: FileList) {
    try { setInstalled(await readLocalModels(files)); setIssue('') }
    catch (error) { setIssue(error instanceof Error ? error.message : 'The package could not be read.') }
  }

  async function importEvidence(file?: File) {
    if (!file || !prepared) return
    try {
      if (file.size > 1024 * 1024) throw new Error('Use an annotation JSON under 1 MB.')
      const reviewed = groundTruth(JSON.parse(await file.text()), prepared.imageSha256)
      setEvidence(reviewed)
      setSource(reviewed.source)
      setIssue('')
    } catch (error) { setIssue(error instanceof Error ? error.message : 'Annotation import failed.') }
  }

  function stop() {
    worker.current?.terminate()
    worker.current = undefined
    setStage('')
  }

  function compare() {
    if (!image || !selection.length || worker.current) return
    const models = modelIds.filter(id => selection.includes(id)).map(id => id === v1 ? { id } : installed[id] ?? { id })
    setIssue('')
    resetResults()
    setAttempted(models.map(model => model.id))
    setStage('Preparing image')
    try {
      const active = new Worker(new URL('../domain/model-lab/worker.ts', import.meta.url), { type: 'module' })
      worker.current = active
      active.onmessage = ({ data }: MessageEvent<LabResponse>) => {
        if (worker.current !== active) return
        if (data.kind === 'prepared') setPrepared(data)
        else if (data.kind === 'progress') setStage(data.stage + ' · ' + modelNames[data.id])
        else if (data.kind === 'prediction') setPredictions(previous => [...previous, data.result])
        else if (data.kind === 'error' && data.id) {
          const id = data.id
          setErrors(previous => ({ ...previous, [id]: data.message }))
        } else if (data.kind === 'error') setIssue(data.message)
        else if (data.kind === 'done') stop()
      }
      const fail = () => { setIssue('The browser worker stopped. Try running one model at a time.'); stop() }
      active.onerror = fail
      active.onmessageerror = fail
      active.postMessage({ image, models } satisfies LabRequest)
    } catch {
      stop()
      setIssue('The browser worker could not start.')
    }
  }

  function exportResults(format: 'json' | 'csv') {
    if (!image || !prepared) return
    const report = {
      schema: 1, runtime: 'onnxruntime-web/wasm',
      image: { name: image.name, sha256: prepared.imageSha256, width: prepared.transform.width,
        height: prepared.transform.height, source: source.trim() || undefined },
      confidence: threshold, preprocessingMs: prepared.preprocessingMs, evidence, models: summaries, errors,
    }
    download('kostmate-comparison.' + format, format === 'json' ? JSON.stringify(report, null, 2) : comparisonCsv(report),
      format === 'json' ? 'application/json' : 'text/csv;charset=utf-8')
  }

  return <>
    <PageHeading title="Model Comparison Lab" detail="Compare KostMate models on the same photo. Images and predictions stay in your browser." />
    <section className="card lab-controls" aria-label="Comparison controls">
      <div className="lab-inputs">
        <label>Photo <input type="file" accept="image/jpeg,image/png,image/webp" disabled={!!stage}
          onChange={event => chooseImage(event.target.files?.[0])} /></label>
        <label>Verified V2 package <input type="file" accept=".json,.onnx" multiple disabled={!!stage}
          onChange={event => { if (event.target.files?.length) void chooseModels(event.target.files) }} /></label>
      </div>
      <fieldset>
        <legend>Models to run</legend>
        <div className="lab-actions">
          {modelIds.map(id => <label key={id} className="lab-choice">
            <input type="checkbox" checked={selection.includes(id)} disabled={!!stage}
              onChange={event => setSelection(previous => event.target.checked
                ? [...previous, id] : previous.filter(item => item !== id))} />
            {modelNames[id]}{id !== v1 && !installed[id] && ' (file needed)'}
          </label>)}
        </div>
      </fieldset>
      <div className="lab-actions">
        <button type="button" className="button primary" disabled={!image || !selection.length || !!stage} onClick={compare}>
          <FlaskConical size={18} />Run comparison</button>
        {stage && <button type="button" className="button secondary" onClick={stop}>Cancel</button>}
        <span role="status">{stage}</span>
        {predictions.length > 0 && !stage && <>
          <button className="button secondary" onClick={() => exportResults('json')}><Download size={16} />JSON</button>
          <button className="button secondary" onClick={() => exportResults('csv')}><Download size={16} />CSV</button>
        </>}
      </div>
      <div className="lab-actions">
        <label>Confidence {threshold.toFixed(2)} <input aria-label="Shared confidence threshold" type="range"
          min="0.01" max="1" step="0.01" value={threshold} onChange={event => setThreshold(+event.target.value)} /></label>
        {presets.map(value => <button key={value} type="button" className="button secondary"
          aria-pressed={value === threshold} onClick={() => setThreshold(value)}>{value.toFixed(2)}</button>)}
      </div>
      {issue && <p role="alert">{issue}</p>}
    </section>
    {!preview ? <EmptyState title="Choose a photo to compare" detail="Use the same photo to check missed objects and class differences." />
      : <div className="lab-grid">
        <section className="card lab-panel"><h2>Original image</h2><Photo url={preview} title="Original upload" />
          {prepared && <p>Shared preprocessing {milliseconds(prepared.preprocessingMs)}</p>}
        </section>
        {(attempted.length ? attempted : selection).map(id => {
          const result = summaries.find(item => item.id === id)
          return <section key={id} className="card lab-panel" aria-label={modelNames[id]}>
            <h2>{modelNames[id]}</h2>
            <Photo url={preview} title={modelNames[id] + ' predictions'} result={result} />
            {errors[id] ? <p role="alert">{errors[id]}</p> : result
              ? <>
                <p>{result.detectionCount} {result.detectionCount === 1 ? 'detection' : 'detections'}</p>
                {result.detectionCount > 0
                  ? <><p>{Object.entries(result.counts).filter(([, count]) => count).map(([key, count]) => key + ' × ' + count).join(', ')}</p>
                    <ul className="lab-detections">{result.detections.map(item =>
                      <li key={item.id}>{item.name} {(item.confidence! * 100).toFixed(1)}%</li>)}</ul></>
                  : <p>No boxes at this confidence threshold.</p>}
                <dl className="lab-timing">
                  <dt>Model size</dt><dd>{(result.sizeBytes / 1048576).toFixed(2)} MiB</dd>
                  <dt>Load and verify</dt><dd>{milliseconds(result.loadingMs)}</dd>
                  <dt>First inference</dt><dd>{milliseconds(result.firstInferenceMs)}</dd>
                  <dt>Warm inference</dt><dd>{milliseconds(result.inferenceMs)}</dd>
                  <dt>Postprocessing</dt><dd>{milliseconds(result.postprocessingMs)}</dd>
                </dl>
                {result.evaluation && <p>IoU ≥ 0.50 · {result.evaluation.correct.length} correct · {result.evaluation.incorrectClass.length} wrong class · {result.evaluation.falsePositives.length} unmatched predictions · {result.evaluation.falseNegatives.length} missed annotations</p>}
              </> : <p>{stage ? 'Waiting for result…' : 'Ready to run.'}</p>}
          </section>
        })}
      </div>}
    {prepared && <section className="card lab-controls" aria-label="Evaluation evidence">
      <h2>Image provenance and annotations</h2>
      <p>SHA-256 <code>{prepared.imageSha256}</code></p>
      <div className="lab-inputs">
        <label>Image source <input value={source} readOnly={!!evidence} onChange={event => setSource(event.target.value)}
          placeholder="Publisher, URL or capture notes" /></label>
        <label>Ground-truth JSON <input type="file" accept=".json" disabled={!!stage}
          onChange={event => { void importEvidence(event.target.files?.[0]) }} /></label>
      </div>
      {evidence ? <div className="lab-actions"><p>{evidence.boxes.length} annotations · {evidence.scope.replace('_', ' ')}</p>
        <button className="button secondary" onClick={() => setEvidence(undefined)}>Remove annotations</button></div>
        : <p>Import reviewed annotations to count errors. External candidates require a separate independence review.</p>}
    </section>}
  </>
}
