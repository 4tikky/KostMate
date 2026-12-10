import { useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Camera, ImagePlus, Info, Plus, ScanLine, Trash2, UploadCloud, X } from 'lucide-react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { CategoryIcon, PageHeading } from '../components/ui'
import { correctDetection, detectionDraft, reviewDetections, type Detection, type DetectionService, type ScanStage, type ScanTimings } from '../domain/detection'
import { browserDetection } from '../domain/onnx/browser-service'
import { initialConfidence, minimumReviewConfidence, modelClasses } from '../domain/onnx/contract'
import { scannerSamples, sampleUrl, type ScannerSample } from '../domain/onnx/samples'
import { addInventory, categories, categoryKeys, detectable, titleCase, type Category, type DetectedClass } from '../domain/inventory'
import { useStore } from '../state'

type SelectedImage = { file: File } | { sample: ScannerSample }
const stageLabels: Record<ScanStage, string> = {
  starting: 'Preparing detector…',
  downloading: 'Downloading model…', initializing: 'Initializing model…',
  preprocessing: 'Preparing image…', detecting: 'Detecting objects…', postprocessing: 'Restoring boxes…',
}
const ms = (duration: number) => Math.round(duration) + ' ms'

function ScanTiming({ timing }: { timing: ScanTimings }) {
  return <details className="scan-timing">
    <summary>{timing.cold ? 'Cold start' : 'Warm scan'} · {timing.provider.toUpperCase()} · {ms(timing.totalMs)}</summary>
    <dl>
      <div><dt>Model download</dt><dd>{timing.cold ? ms(timing.modelDownloadMs) : 'Cached session'}</dd></div>
      <div><dt>Session initialization</dt><dd>{timing.sessionInitMs ? ms(timing.sessionInitMs) : 'Reused'}</dd></div>
      <div><dt>Image preprocessing</dt><dd>{ms(timing.preprocessingMs)}</dd></div>
      <div><dt>Inference</dt><dd>{ms(timing.inferenceMs)}</dd></div>
      <div><dt>Postprocessing</dt><dd>{ms(timing.postprocessingMs)}</dd></div>
    </dl>
  </details>
}

export function Scanner({ service = browserDetection }: { service?: DetectionService }) {
  const [params] = useSearchParams()
  const [selection, setSelection] = useState<SelectedImage | null>(() => params.has('demo') && scannerSamples[0] ? { sample: scannerSamples[0] } : null)
  const [preview, setPreview] = useState('')
  const [threshold, setThreshold] = useState(initialConfidence)
  const [busy, setBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [dragged, setDragged] = useState(false)
  const [scanned, setScanned] = useState(false)
  const [error, setError] = useState('')
  const [results, setResults] = useState<Detection[]>([])
  const [stage, setStage] = useState<ScanStage>('starting')
  const [timings, setTimings] = useState<ScanTimings>()
  const control = useRef<AbortController>(undefined)
  const commitLock = useRef(false)
  const { change } = useStore()
  const navigate = useNavigate()
  const visible = reviewDetections(results, threshold)
  const sample = selection && 'sample' in selection ? selection.sample : undefined

  useEffect(() => () => control.current?.abort(), [])
  useEffect(() => {
    const file = selection && 'file' in selection ? selection.file : undefined
    const url = file ? URL.createObjectURL(file) : sample ? sampleUrl(sample).href : ''
    setPreview(url)
    return () => { if (file) URL.revokeObjectURL(url) }
  }, [selection, sample])

  function select(image: SelectedImage | null) {
    if (commitLock.current) return
    control.current?.abort()
    control.current = undefined
    setResults([])
    setError('')
    setScanned(false)
    setBusy(false)
    setTimings(undefined)
    const file = image && 'file' in image ? image.file : undefined
    if (file && !/^image\/(png|jpeg|webp|gif|avif|bmp)$/.test(file.type)) {
      setSelection(null)
      setError('Choose a JPG, PNG, WebP, GIF, AVIF, or BMP image.')
      return
    }
    if (file && file.size > 15 * 1024 * 1024) {
      setSelection(null)
      setError('Choose an image under 15 MB.')
      return
    }
    setSelection(image)
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragged(false)
    if (event.dataTransfer.files[0]) select({ file: event.dataTransfer.files[0] })
  }

  async function scan() {
    if (!selection || control.current || commitLock.current || !preview) return
    const controller = new AbortController()
    control.current = controller
    const current = () => control.current === controller && !controller.signal.aborted
    setBusy(true)
    setScanned(false)
    setTimings(undefined)
    setStage('starting')
    setError('')
    setResults((previous) => previous.filter((item) => item.source === 'manual'))
    try {
      const detections = await service.detect('file' in selection ? selection.file : sampleUrl(selection.sample), {
        signal: controller.signal,
        minimumConfidence: minimumReviewConfidence,
        onStage: (value) => { if (current()) setStage(value) },
        onTimings: (value) => { if (current()) setTimings(value) },
      })
      if (current()) {
        setResults((previous) => [...detections, ...previous.filter((item) => item.source === 'manual')])
        setScanned(true)
      }
    } catch (failure) {
      if (current()) setError(failure instanceof Error ? failure.message : 'Detection failed. Try again.')
    } finally {
      if (current()) { control.current = undefined; setBusy(false) }
    }
  }

  function update(id: string, patch: Partial<Pick<Detection, 'name' | 'category' | 'quantity' | 'detectedClass'>>) {
    setResults((current) => current.map((item) => item.id === id ? correctDetection(item, patch) : item))
  }

  async function save(event: FormEvent) {
    event.preventDefault()
    if (!visible.length || control.current || commitLock.current) return
    commitLock.current = true
    setSaving(true)
    try {
      if (await change((state) => addInventory(state, visible.map(detectionDraft)), 'Items added to your inventory.')) navigate('/inventory')
    } finally {
      commitLock.current = false
      setSaving(false)
    }
  }

  return <>
    <PageHeading title="Smart scanner" detail="Turn a snapshot into an inventory you can review." />
    <div className="notice"><Info size={20} /><div><strong>On-device detection</strong><p>YOLO26n processes your photo in this browser. Review suggestions before saving.</p></div></div>
    <div className="scanner-grid">
      <section className="card panel" onDragOver={(e) => { e.preventDefault(); setDragged(true) }} onDragLeave={() => setDragged(false)} onDrop={drop}>
        <div className="panel-heading"><h2>Image preview</h2>
          {selection && <button className="icon-button" aria-label="Remove image" disabled={saving} onClick={() => select(null)}><X size={20} /></button>}
        </div>
        {preview ? <div className="preview-container">
          <div className="preview-frame">
            <img key={preview} src={preview} alt={sample?.label ?? 'Selected image for scanning'} onError={() => {
              select(null); setError('This image could not be displayed. Choose another file.')
            }} />
            {visible.flatMap((item) => item.bounds ? [<div key={item.id} className="detection-box" aria-hidden="true" style={{
              left: item.bounds.x * 100 + '%', top: item.bounds.y * 100 + '%', width: item.bounds.width * 100 + '%', height: item.bounds.height * 100 + '%',
            }}><span>{item.name} {Math.round((item.confidence ?? 0) * 100)}%</span></div>] : [])}
          </div>
        </div> : <div className={`drop-zone ${dragged ? 'dragged' : ''}`}>
          <span className="upload-icon"><UploadCloud size={31} strokeWidth={1.6} /></span>
          <h3>Drop an image here</h3><p>JPG, PNG, WebP and more · up to 15 MB</p>
        </div>}
        <div className="inline-actions upload-actions">
          <label className="button secondary file-button"><ImagePlus size={17} /> {selection ? 'Change image' : 'Choose image'}
            <input type="file" disabled={saving} aria-label="Choose image file" accept="image/*" onChange={(event) => {
              const file = event.target.files?.[0]; if (file) select({ file }); event.target.value = ''
            }} />
          </label>
          <label className="button secondary file-button"><Camera size={17} /> Take photo
            <input type="file" disabled={saving} aria-label="Take a photo" accept="image/*" capture="environment" onChange={(event) => {
              const file = event.target.files?.[0]; if (file) select({ file }); event.target.value = ''
            }} />
          </label>
        </div>
        {scannerSamples.length > 0 && <div className="scanner-samples" aria-label="Sample gallery">
          {scannerSamples.map((example) => <button className="sample-photo" key={example.id} type="button" disabled={saving}
            aria-pressed={sample?.id === example.id} onClick={() => select({ sample: example })}>
            <img src={sampleUrl(example).href} alt="" /><span>{example.label}</span>
          </button>)}
        </div>}
        <label className="range-label">Confidence threshold <strong>{Math.round(threshold * 100)}%</strong>
          <input type="range" min={minimumReviewConfidence} max=".99" step=".01" value={threshold} onChange={(e) => setThreshold(e.target.valueAsNumber)} />
        </label>
        {error && <p className="form-error" role="alert">{error}</p>}
        <button className="button primary" type="button" disabled={!preview || busy || saving} onClick={() => void scan()}>
          {busy ? <span className="spinner" /> : <ScanLine size={18} />}{busy ? stageLabels[stage] : 'Detect objects'}
        </button>
        {timings && <ScanTiming timing={timings} />}
      </section>
      <form className="card panel results-panel" onSubmit={save}>
        <div className="panel-heading"><h2>Review items</h2><span className="count-label" aria-live="polite">{visible.length} entries</span></div>
        {busy && <p role="status" className="panel-empty">{stageLabels[stage]}</p>}
        {!busy && !visible.length && <p className="panel-empty">{scanned ? 'No objects were found at this confidence threshold. Adjust the threshold, try another photo, or add an item manually.' : 'Scan an image or add a missed item manually.'}</p>}
        <div className="result-list">
          {visible.map((item, index) => <section className="result-card" aria-label={`Review item ${index + 1}`} key={item.id}>
            <div className="result-heading"><CategoryIcon category={item.category} size={17} />
              <span>{item.confidence === undefined ? 'Manual entry' : `${item.source === 'onnx_corrected' ? 'Corrected' : item.source === 'simulated' ? 'Test fixture' : 'YOLO26n'} · ${Math.round(item.confidence * 100)}% model confidence`}</span>
              <button type="button" className="icon-button" aria-label={`Remove ${item.name || 'item'} detection`} onClick={() => setResults((rows) => rows.filter((row) => row.id !== item.id))}><Trash2 size={17} /></button>
            </div>
            <label>Item name<input required maxLength={100} value={item.name} onChange={(e) => update(item.id, { name: e.target.value })} /></label>
            {item.originalDetectedClass && <label>Detected class<select value={item.detectedClass ?? ''} onChange={(event) => {
              const choice = event.target.value as DetectedClass | ''
              update(item.id, choice ? { detectedClass: choice, category: detectable[choice], name: titleCase(choice) } : { detectedClass: undefined })
            }}><option value="">Unclassified</option>{modelClasses.map((name) => <option key={name} value={name}>{titleCase(name)}</option>)}</select></label>}
            <div className="form-grid">
              <label>Category<select value={item.category} onChange={(e) => update(item.id, { category: e.target.value as Category })}>
                {categoryKeys.map((key) => <option value={key} key={key}>{categories[key]}</option>)}
              </select></label>
              <label>Quantity<input type="number" required step="1" min="1" value={Number.isNaN(item.quantity) ? '' : item.quantity} onChange={(e) => update(item.id, { quantity: e.target.valueAsNumber })} /></label>
            </div>
          </section>)}
        </div>
        <button type="button" className="button secondary add-missed" onClick={() => setResults((items) => [
          ...items, { id: crypto.randomUUID(), name: '', category: 'other', quantity: 1, source: 'manual' },
        ])}><Plus size={17} /> Add missed item</button>
        <div className="result-footer"><span aria-live="polite">{visible.reduce((sum, item) => sum + (item.quantity || 0), 0)} objects</span>
          <button className="button primary" disabled={!visible.length || saving || busy}>{saving ? 'Saving…' : 'Add to Inventory'}</button>
        </div>
        {visible.length > 0 && <p className="form-hint">Add brand and product dates in Inventory after saving.</p>}
        <Link to="/inventory" className="text-link">View inventory</Link>
      </form>
    </div>
  </>
}
