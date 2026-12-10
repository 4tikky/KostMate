import { useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Camera, ImagePlus, Info, Plus, ScanLine, Trash2, UploadCloud, X } from 'lucide-react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { CategoryIcon, PageHeading } from '../components/ui'
import { SimulatedDetectionService, detectionDraft, reviewDetections, type Detection, type DetectionService } from '../domain/detection'
import { addInventory, categories, categoryKeys, type Category } from '../domain/inventory'
import { useStore } from '../state'

type SelectedImage = { file?: File; demo?: true }
const demoPath = '/images/kitchen.webp'
const simulated = new SimulatedDetectionService()

export function Scanner({ service = simulated }: { service?: DetectionService }) {
  const [params] = useSearchParams()
  const [selection, setSelection] = useState<SelectedImage | null>(() => params.has('demo') ? { demo: true } : null)
  const [preview, setPreview] = useState('')
  const [threshold, setThreshold] = useState(.65)
  const [busy, setBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [dragged, setDragged] = useState(false)
  const [scanned, setScanned] = useState(false)
  const [error, setError] = useState('')
  const [results, setResults] = useState<Detection[]>([])
  const control = useRef<AbortController>(undefined)
  const { change } = useStore()
  const navigate = useNavigate()
  const visible = reviewDetections(results, threshold)

  useEffect(() => () => control.current?.abort(), [])
  useEffect(() => {
    const url = selection?.file ? URL.createObjectURL(selection.file) : selection?.demo ? demoPath : ''
    setPreview(url)
    return () => { if (selection?.file) URL.revokeObjectURL(url) }
  }, [selection])

  function select(image: SelectedImage | null) {
    if (image?.file && !/^image\/(png|jpeg|webp|gif|avif|bmp)$/.test(image.file.type)) {
      setError('Choose a JPG, PNG, WebP, GIF, AVIF, or BMP image.')
      return
    }
    if (image?.file && image.file.size > 15 * 1024 * 1024) {
      setError('Choose an image under 15 MB.')
      return
    }
    control.current?.abort()
    setSelection(image)
    setResults([])
    setError('')
    setScanned(false)
    setBusy(false)
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragged(false)
    if (event.dataTransfer.files[0]) select({ file: event.dataTransfer.files[0] })
  }

  async function scan() {
    if (!selection || busy || !preview) return
    const controller = new AbortController()
    control.current = controller
    setBusy(true)
    setError('')
    try {
      const detections = await service.detect(selection.file ?? new URL(demoPath, window.location.origin), { signal: controller.signal })
      if (!controller.signal.aborted) {
        setResults((previous) => [...detections, ...previous.filter((item) => item.confidence === undefined)])
        setScanned(true)
      }
    } catch {
      if (!controller.signal.aborted) setError('The simulated scan could not finish. Please try again.')
    } finally { if (!controller.signal.aborted) setBusy(false) }
  }

  function update(id: string, patch: Partial<Detection>) {
    setResults((current) => current.map((item) => item.id === id ? { ...item, ...patch } : item))
  }

  async function save(event: FormEvent) {
    event.preventDefault()
    if (!visible.length) return
    setSaving(true)
    if (await change((state) => addInventory(state, visible.map(detectionDraft)), 'Items added to your inventory.')) navigate('/inventory')
    else setSaving(false)
  }

  return <>
    <PageHeading title="Smart scanner" detail="Turn a snapshot into an inventory you can review." />
    <div className="notice"><Info size={20} /><div><strong>Simulated detection</strong><p>This development demo shows preset boxes and confidence values. Review each item before adding it.</p></div></div>
    <div className="scanner-grid">
      <section className="card panel">
        <div className="panel-heading"><h2>Image preview</h2>
          {selection && <button className="icon-button" aria-label="Remove image" onClick={() => select(null)}><X size={20} /></button>}
        </div>
        {preview ? <div className="preview-container">
          <div className="preview-frame">
            <img src={preview} alt="Selected image for scanning" onError={() => { setError('This image could not be displayed. Choose another file.'); setPreview('') }} />
            {visible.flatMap((item) => item.bounds ? [<div key={item.id} className="detection-box" aria-hidden="true" style={{
              left: `${item.bounds.x * 100}%`, top: `${item.bounds.y * 100}%`, width: `${item.bounds.width * 100}%`, height: `${item.bounds.height * 100}%`,
            }}><span>{item.name} {Math.round((item.confidence ?? 0) * 100)}%</span></div>] : [])}
          </div>
        </div> : <div className={`drop-zone ${dragged ? 'dragged' : ''}`} onDragOver={(e) => { e.preventDefault(); setDragged(true) }}
          onDragLeave={() => setDragged(false)} onDrop={drop}>
          <span className="upload-icon"><UploadCloud size={31} strokeWidth={1.6} /></span>
          <h3>Drop an image here</h3><p>JPG, PNG, WebP and more · up to 15 MB</p>
        </div>}
        <div className="inline-actions upload-actions">
          <label className="button secondary file-button"><ImagePlus size={17} /> {selection ? 'Change image' : 'Choose image'}
            <input type="file" aria-label="Choose image file" accept="image/*" onChange={(event) => {
              const file = event.target.files?.[0]; if (file) select({ file }); event.target.value = ''
            }} />
          </label>
          <label className="button secondary file-button"><Camera size={17} /> Take photo
            <input type="file" aria-label="Take a photo" accept="image/*" capture="environment" onChange={(event) => {
              const file = event.target.files?.[0]; if (file) select({ file }); event.target.value = ''
            }} />
          </label>
          {!selection && <button className="text-link" type="button" onClick={() => select({ demo: true })}>Use sample photo</button>}
        </div>
        <label className="range-label">Confidence threshold <strong>{Math.round(threshold * 100)}%</strong>
          <input type="range" min=".25" max=".99" step=".01" value={threshold} onChange={(e) => setThreshold(e.target.valueAsNumber)} />
        </label>
        {error && <p className="form-error" role="alert">{error}</p>}
        <button className="button primary" type="button" disabled={!preview || busy} onClick={() => void scan()}>
          {busy ? <span className="spinner" /> : <ScanLine size={18} />}{busy ? 'Simulating scan…' : 'Run simulated scan'}
        </button>
      </section>
      <form className="card panel results-panel" onSubmit={save}>
        <div className="panel-heading"><h2>Review items</h2><span className="count-label" aria-live="polite">{visible.length} entries</span></div>
        {busy && <p role="status" className="panel-empty">Preparing sample detections…</p>}
        {!busy && !visible.length && <p className="panel-empty">{scanned ? 'No items meet this confidence threshold. Lower it or add an item manually.' : 'Run a simulated scan or add a missed item manually.'}</p>}
        <div className="result-list">
          {visible.map((item, index) => <section className="result-card" aria-label={`Review item ${index + 1}`} key={item.id}>
            <div className="result-heading"><CategoryIcon category={item.category} size={17} />
              <span>{item.confidence === undefined ? 'Manual entry' : `Simulated · ${Math.round(item.confidence * 100)}% confidence`}</span>
              <button type="button" className="icon-button" aria-label={`Remove ${item.name || 'item'} detection`} onClick={() => setResults((rows) => rows.filter((row) => row.id !== item.id))}><Trash2 size={17} /></button>
            </div>
            <label>Item name<input required maxLength={100} value={item.name} onChange={(e) => update(item.id, { name: e.target.value })} /></label>
            <div className="form-grid">
              <label>Category<select value={item.category} onChange={(e) => update(item.id, { category: e.target.value as Category })}>
                {categoryKeys.map((key) => <option value={key} key={key}>{categories[key]}</option>)}
              </select></label>
              <label>Quantity<input type="number" required step="1" min="1" value={Number.isNaN(item.quantity) ? '' : item.quantity} onChange={(e) => update(item.id, { quantity: e.target.valueAsNumber })} /></label>
            </div>
          </section>)}
        </div>
        <button type="button" className="button secondary add-missed" onClick={() => setResults((items) => [
          ...items, { id: crypto.randomUUID(), name: '', category: 'other', quantity: 1 },
        ])}><Plus size={17} /> Add missed item</button>
        <div className="result-footer"><span aria-live="polite">{visible.reduce((sum, item) => sum + (item.quantity || 0), 0)} objects</span>
          <button className="button primary" disabled={!visible.length || saving || busy}>{saving ? 'Saving…' : 'Add to Inventory'}</button>
        </div>
        <Link to="/inventory" className="text-link">View inventory</Link>
      </form>
    </div>
  </>
}
