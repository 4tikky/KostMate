import { useState } from 'react'
import { Check, Grid2X2, List, Minus, Pencil, Plus, Search, Trash2 } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import { Confirm, EmptyState, ExpiryChip, ItemVisual, Modal, PageHeading, ScanLink } from '../components/ui'
import { ItemForm } from '../components/ItemForm'
import { addInventory, adjustInventory, categories, categoryKeys, dateLabel, deadline, editInventory,
  expiryLabels, filterInventory, isLowStock, removeInventory, type InventoryQuery, type Item } from '../domain/inventory'
import { useStore } from '../state'

function Quantity({ item }: { item: Item }) {
  const { change } = useStore()
  return <div className="quantity" aria-label={`Quantity of ${item.name}`}>
    <button className="icon-button" aria-label={`Decrease ${item.name} quantity`} disabled={item.quantity <= 0}
      onClick={() => void change((state) => adjustInventory(state, item.id, -1), 'Quantity updated.')}><Minus size={15}/></button>
    <span>{item.quantity} {item.unit}</span>
    <button className="icon-button" aria-label={`Increase ${item.name} quantity`}
      onClick={() => void change((state) => adjustInventory(state, item.id, 1), 'Quantity updated.')}><Plus size={15}/></button>
  </div>
}

function ItemDetails({ item, days, close, edit, remove }: {
  item: Item; days: number; close: () => void; edit: () => void; remove: () => void
}) {
  const { change } = useStore()
  const due = deadline(item, days)
  return <Modal close={close} title={item.name}>
    <div className="details-top"><ItemVisual item={item} /><div><p>{categories[item.category]}{item.brand && ` · ${item.brand}`}</p><ExpiryChip item={item} days={days} /></div><Quantity item={item} /></div>
    <dl className="details-grid">
      <div><dt>Purchased</dt><dd>{dateLabel(item.purchasedOn)}</dd></div>
      <div><dt>Manufacturer expiration</dt><dd>{due.manufacturer ? dateLabel(due.manufacturer) : item.expiryKind === 'not_applicable' ? 'Not applicable' : 'Unknown'}</dd></div>
      <div><dt>Opened</dt><dd>{item.openedOn ? dateLabel(item.openedOn) : 'Not recorded'}</dd></div>
      <div><dt>Period after opening</dt><dd>{item.paoMonths ? `${item.paoMonths} months` : 'Not recorded'}</dd></div>
      <div><dt>Estimated PAO deadline</dt><dd>{due.pao ? dateLabel(due.pao) : 'Unavailable'}</dd></div>
      <div><dt>Effective deadline</dt><dd>{due.date ? dateLabel(due.date) : 'Unavailable'}</dd></div>
      <div><dt>Low-stock threshold</dt><dd>{item.lowStockAt ?? 'Not set'}</dd></div>
      <div><dt>Source</dt><dd>{item.detectionOrigin === 'onnx_corrected' ? 'Corrected model prediction'
        : item.detectionOrigin === 'onnx' ? 'YOLO26n prediction' : item.detectionOrigin === 'simulated' ? 'Simulated suggestion'
        : item.demo ? 'Sample item' : 'Manual entry'}</dd></div>
      {item.detectedClass && <div><dt>Class</dt><dd>{item.detectedClass}</dd></div>}
      {item.originalDetectedClass && <div><dt>Original model suggestion</dt>
        <dd>{item.originalDetectedClass}{item.modelConfidence !== undefined && ' · ' + Math.round(item.modelConfidence * 100) + '%'}</dd>
      </div>}
    </dl>
    {item.notes && <p className="item-notes">{item.notes}</p>}
    <div className="detail-actions">
      <button className="button secondary" onClick={edit}><Pencil size={16} /> Edit item</button>
      <button className="button secondary" disabled={item.quantity <= 0} onClick={() => void change((s) => adjustInventory(s, item.id, -item.quantity, true), 'Marked as consumed.')}><Check size={17} /> Mark as consumed</button>
      <button className="button danger" onClick={remove}><Trash2 size={16} /> Delete</button>
    </div>
  </Modal>
}

export function Inventory() {
  const { state, change } = useStore()
  const [params, setParams] = useSearchParams()
  const [category, setCategory] = useState<InventoryQuery['category']>('all')
  const [status, setStatus] = useState<InventoryQuery['status']>('all')
  const [sort, setSort] = useState<InventoryQuery['sort']>('updated')
  const [editing, setEditing] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const { inventory, settings } = state
  const search = params.get('q') ?? ''
  const active = inventory.find((item) => item.id === params.get('item'))
  const adding = params.has('add')
  const shown = filterInventory(inventory, { category, search, status, sort, warningDays: settings.warningDays })

  function query(key: string, value?: string, replace = false) {
    const updated = new URLSearchParams(params)
    if (value) updated.set(key, value)
    else updated.delete(key)
    if (key === 'add') updated.delete('item')
    if (key === 'item') updated.delete('add')
    setParams(updated, { replace })
  }
  function close() {
    setEditing(false)
    setDeleting(false)
    query(adding ? 'add' : 'item', undefined, true)
  }
  const addButton = <button className="button primary" onClick={() => query('add', '1')}><Plus size={18} /> Add item</button>
  return <>
    <PageHeading title="Inventory" detail="A place for everything you own." action={addButton} />
    <div className="inventory-tools card">
      <label className="search-field"><Search size={17} /><input aria-label="Filter items by name" placeholder="Search items…" value={search} onChange={(e) => query('q', e.target.value, true)} /></label>
      <select aria-label="Category filter" value={category} onChange={(e) => setCategory(e.target.value as InventoryQuery['category'])}>
        <option value="all">All categories</option>{categoryKeys.map((key) => <option key={key} value={key}>{categories[key]}</option>)}
      </select>
      <select aria-label="Expiry status filter" value={status} onChange={(e) => setStatus(e.target.value as InventoryQuery['status'])}>
        <option value="all">All expiry statuses</option>{Object.entries(expiryLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
      <select aria-label="Sort inventory" value={sort} onChange={(e) => setSort(e.target.value as InventoryQuery['sort'])}>
        <option value="updated">Recently updated</option><option value="purchase">Purchase date</option><option value="name">Name</option><option value="quantity">Quantity</option><option value="expiry">Expiry date</option>
      </select>
      <div className="view-switch" aria-label="Inventory view">
        <button aria-label="Grid view" aria-pressed={settings.inventoryView === 'grid'} onClick={() => void change((s) => ({ ...s, settings: { ...s.settings, inventoryView: 'grid' } }))}><Grid2X2 size={17} /></button>
        <button aria-label="List view" aria-pressed={settings.inventoryView === 'list'} onClick={() => void change((s) => ({ ...s, settings: { ...s.settings, inventoryView: 'list' } }))}><List size={19} /></button>
      </div>
    </div>
    {shown.length ? <>
      <p className="result-count" aria-live="polite">{shown.length} {shown.length === 1 ? 'item' : 'items'}</p>
      <div className={`inventory-items ${settings.inventoryView}`}>
        {shown.map((item) => <article className="card item-card" key={item.id}>
          <div className="item-summary"><ItemVisual item={item} /><div>
            <button className="item-title" onClick={() => query('item', item.id)}>{item.name}</button>
            <p>{categories[item.category]}{item.brand ? ` · ${item.brand}` : ''}</p>
          </div>{item.demo && <span className="sample-label">Sample</span>}</div>
          <div className="item-status"><ExpiryChip item={item} days={settings.warningDays} />{isLowStock(item) && <span className="low-label">Low stock</span>}</div>
          <Quantity item={item} />
        </article>)}
      </div>
    </> : <EmptyState title={inventory.length ? 'No items match' : 'Your shelves are empty'}
      detail={inventory.length ? 'Try a different search or clear the filters.' : 'Add something you own or start with a scan.'}
      action={inventory.length
        ? <button className="button secondary" onClick={() => { setCategory('all'); setStatus('all'); query('q', undefined, true) }}>Clear filters</button>
        : <div className="inline-actions">{addButton}<ScanLink>Open scanner</ScanLink></div>} />}
    {(adding || (active && editing)) && <ItemForm key={active ? `${active.id}:${active.updatedAt}` : 'new'} title={adding ? 'Add item' : 'Edit item'} initial={adding ? undefined : active}
      close={close} save={(draft) => active && !adding
        ? change((s) => {
          if (s.inventory.find((item) => item.id === active.id)?.updatedAt !== active.updatedAt) {
            throw new Error('This item changed. Open the latest version before saving.')
          }
          return editInventory(s, active.id, draft)
        }, 'Item updated.')
        : change((s) => addInventory(s, [draft]), 'Item added.')} />}
    {active && !editing && !deleting && <ItemDetails item={active} days={settings.warningDays} close={close} edit={() => setEditing(true)} remove={() => setDeleting(true)} />}
    {active && deleting && <Confirm title={`Delete ${active.name}?`} detail="This removes the item and its date information from your inventory."
      close={() => setDeleting(false)} confirm={() => { void change((s) => removeInventory(s, active.id), 'Item deleted.').then((ok) => { if (ok) close() }) }} />}
  </>
}
