import { useRef, useState, type ChangeEvent, type FormEvent } from 'react'
import { categories, categoryKeys, dateLabel, deadline, itemDraft, validateItem, type Category, type ExpiryKind, type ItemDraft } from '../domain/inventory'
import { Modal } from './ui'

export async function smallPhoto(file: File): Promise<string> {
  if (!/^image\/(png|jpeg|webp|gif|avif|bmp)$/.test(file.type)) throw new Error('Choose a supported image file.')
  if (file.size > 15 * 1024 * 1024) throw new Error('Choose an image under 15 MB.')
  const bitmap = await createImageBitmap(file)
  try {
    const scale = Math.min(1, 520 / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(bitmap.width * scale))
    canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    const context = canvas.getContext('2d')
    if (!context) throw new Error('Image preview is unavailable.')
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/webp', .78)
  } finally { bitmap.close() }
}

export function ItemForm({ initial, title, close, save }: {
  initial?: ItemDraft; title: string; close: () => void; save: (draft: ItemDraft) => Promise<boolean>
}) {
  const inFlight = useRef(false)
  const [item, setItem] = useState(initial ?? itemDraft())
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const [imageLoading, setImageLoading] = useState(false)
  const update = <K extends keyof ItemDraft>(key: K, value: ItemDraft[K]) => setItem((old) => ({ ...old, [key]: value }))
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (inFlight.current || imageLoading) return
    const error = validateItem(item)
    if (error) { setError(error); return }
    inFlight.current = true
    setSaving(true)
    try {
      if (await save({ ...item, expiresOn: item.expiryKind === 'known' ? item.expiresOn : undefined })) close()
    } finally {
      inFlight.current = false
      setSaving(false)
    }
  }
  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (!file) return
    setImageLoading(true)
    setError('')
    try { update('image', await smallPhoto(file)) }
    catch (error) { setError(error instanceof Error ? error.message : 'This image could not be read.') }
    finally { setImageLoading(false) }
  }
  const pao = deadline(item, 7).pao
  return <Modal title={title} close={close}>
    <form onSubmit={submit} className="form-grid">
      <label>Item name<input autoFocus required maxLength={100} value={item.name} onChange={(e) => update('name', e.target.value)} placeholder="e.g. Oat milk" /></label>
      <label>Category<select value={item.category} onChange={(e) => update('category', e.target.value as Category)}>
        {categoryKeys.map((key) => <option key={key} value={key}>{categories[key]}</option>)}
      </select></label>
      <label>Quantity<input required type="number" step="any" min="0" value={Number.isNaN(item.quantity) ? '' : item.quantity} onChange={(e) => update('quantity', e.target.valueAsNumber)} /></label>
      <label>Unit<input required maxLength={24} value={item.unit} onChange={(e) => update('unit', e.target.value)} placeholder="pcs, bottle, bag…" /></label>
      <label>Brand <small>Optional</small><input maxLength={80} value={item.brand ?? ''} onChange={(e) => update('brand', e.target.value || undefined)} /></label>
      <label>Purchase date<input type="date" required value={item.purchasedOn} onChange={(e) => update('purchasedOn', e.target.value)} /></label>
      <label>Expiration information<select value={item.expiryKind} onChange={(e) => update('expiryKind', e.target.value as ExpiryKind)}>
        <option value="unknown">Unknown</option><option value="known">Known date</option><option value="not_applicable">Not applicable</option>
      </select></label>
      {item.expiryKind === 'known' && <label>Manufacturer expiration<input required type="date" value={item.expiresOn ?? ''} onChange={(e) => update('expiresOn', e.target.value || undefined)} /></label>}
      <label>Opened date <small>Optional</small><input type="date" value={item.openedOn ?? ''} onChange={(e) => update('openedOn', e.target.value || undefined)} /></label>
      <label>PAO months <small>Optional</small><input type="number" min="1" max="120" step="1" value={item.paoMonths ?? ''} onChange={(e) => update('paoMonths', e.target.value === '' ? undefined : e.target.valueAsNumber)} /></label>
      {pao && <p className="wide form-hint">Estimated period-after-opening deadline: {dateLabel(pao)}</p>}
      <label>Low-stock threshold <small>Optional</small><input type="number" min="0" step="any" value={item.lowStockAt ?? ''} onChange={(e) => update('lowStockAt', e.target.value === '' ? undefined : e.target.valueAsNumber)} /></label>
      <label>Item photo <small>Optional</small><input type="file" accept="image/png,image/jpeg,image/webp,image/gif,image/avif,image/bmp" onChange={upload} /></label>
      {item.image && <div className="wide form-image"><img src={item.image} alt="Selected item" /><button type="button" className="text-link" onClick={() => update('image', undefined)}>Remove photo</button></div>}
      <label className="wide">Notes <small>Optional</small><textarea rows={2} maxLength={1000} value={item.notes} onChange={(e) => update('notes', e.target.value)} /></label>
      {error && <p role="alert" className="wide form-error">{error}</p>}
      <div className="wide form-actions"><button type="button" className="button secondary" onClick={close}>Cancel</button>
        <button className="button primary" disabled={saving || imageLoading}>{saving ? 'Saving…' : imageLoading ? 'Reading photo…' : 'Save item'}</button>
      </div>
    </form>
  </Modal>
}
