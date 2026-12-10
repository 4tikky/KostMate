import { useRef, useState, type FormEvent } from 'react'
import { Check, Pencil, Plus, Trash2 } from 'lucide-react'
import { CategoryIcon, EmptyState, Modal, PageHeading } from '../components/ui'
import { addShopping, categories, categoryKeys, isLowStock, removeShopping, updateShopping,
  type Category, type ShoppingDraft, type ShoppingItem } from '../domain/inventory'
import { useStore } from '../state'

function ShoppingEditor({ item, close, save }: { item?: ShoppingItem; close: () => void; save: (draft: ShoppingDraft) => Promise<boolean> }) {
  const [draft, setDraft] = useState<ShoppingDraft>(item ?? { name: '', category: 'pantry', quantity: 1 })
  const [saving, setSaving] = useState(false)
  const inFlight = useRef(false)
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (inFlight.current) return
    inFlight.current = true
    setSaving(true)
    try { if (await save(draft)) close() }
    finally { inFlight.current = false; setSaving(false) }
  }
  return <Modal title={item ? 'Edit shopping item' : 'Add to shopping list'} close={close}>
    <form className="form-grid" onSubmit={submit}>
      <label className="wide">Item name<input autoFocus required maxLength={100} value={draft.name}
        onChange={(e) => setDraft({ ...draft, name: e.target.value })} /></label>
      <label>Category<select value={draft.category} onChange={(e) => setDraft({ ...draft, category: e.target.value as Category })}>
        {categoryKeys.map((key) => <option key={key} value={key}>{categories[key]}</option>)}</select></label>
      <label>Quantity<input required min=".01" step="any" type="number" value={Number.isNaN(draft.quantity) ? '' : draft.quantity}
        onChange={(e) => setDraft({ ...draft, quantity: e.target.valueAsNumber })} /></label>
      <div className="wide form-actions"><button type="button" className="button secondary" onClick={close}>Cancel</button>
        <button className="button primary" disabled={saving}>Save shopping item</button></div>
    </form>
  </Modal>
}

export function Shopping() {
  const { state, change } = useStore()
  const [editor, setEditor] = useState<string>()
  const editing = state.shopping.find((item) => item.id === editor)
  const available = state.inventory.filter((item) => isLowStock(item)
    && !state.shopping.some((row) => row.sourceItemId === item.id && !row.purchased))
  const active = state.shopping.filter((item) => !item.purchased)
  const purchased = state.shopping.filter((item) => item.purchased)
  const add = <button className="button primary" onClick={() => setEditor('new')}><Plus size={18} /> Add shopping item</button>
  function render(item: ShoppingItem) {
    return <div className="shopping-row" key={item.id}>
      {!item.purchased ? <input type="checkbox" aria-label={`Check ${item.name}`} checked={item.checked}
        onChange={(e) => { const checked = e.target.checked; void change((s) => updateShopping(s, item.id, { checked })) }} /> : <Check size={18} />}
      <CategoryIcon category={item.category} size={17} />
      <div className="shopping-text"><strong className={item.checked && !item.purchased ? 'checked-label' : ''}>{item.name}</strong>
        <small>{categories[item.category]} · Qty {item.quantity}{item.demo && ' · Sample'}</small></div>
      {!item.purchased && <button className="button subtle purchase-button" onClick={() => void change((s) => updateShopping(s, item.id, { purchased: true }), 'Marked as purchased.')}>Mark purchased</button>}
      <button className="icon-button" aria-label={`Edit ${item.name}`} onClick={() => setEditor(item.id)}><Pencil size={17} /></button>
      <button className="icon-button" aria-label={`Remove ${item.name}`} onClick={() => void change((s) => removeShopping(s, item.id), 'Shopping item removed.')}><Trash2 size={17} /></button>
    </div>
  }
  return <>
    <PageHeading title="Shopping list" detail="Bring home the things you’re running out of." action={add} />
    {available.length > 0 && <section className="card panel low-stock-panel"><h2>Running low</h2><p>Restock from your inventory.</p>
      <div className="suggestion-grid">{available.map((item) => <div className="suggestion" key={item.id}>
        <CategoryIcon category={item.category} size={17} /><div><strong>{item.name}</strong><small>{item.quantity} {item.unit} left</small></div>
        <button className="icon-button" aria-label={`Add ${item.name} from low stock`} onClick={() => void change(
          (s) => addShopping(s, { name: item.name, category: item.category, quantity: 1 }, item), 'Added to shopping list.',
        )}><Plus size={19} /></button>
      </div>)}</div>
    </section>}
    <div className="section-stack">
      {active.length ? <section className="card panel"><div className="panel-heading"><h2>To buy</h2><span className="count-label">{active.length} items</span></div>{active.map(render)}</section> :
        <EmptyState title="Your list is clear" detail="Add what you need before your next shop." action={add} />}
      {purchased.length > 0 && <section className="card panel"><h2>Purchased</h2>
        <p>To track a purchase in your inventory, add it separately.</p>{purchased.map(render)}
      </section>}
    </div>
    {(editor === 'new' || editing) && <ShoppingEditor
      key={editing ? JSON.stringify([editing.id, editing.name, editing.category, editing.quantity]) : 'new'} item={editing} close={() => setEditor(undefined)}
      save={(draft) => editor === 'new' ? change((s) => addShopping(s, draft), 'Added to shopping list.')
        : change((s) => {
          const current = s.shopping.find((item) => item.id === editing?.id)
          if (!current || current.name !== editing?.name || current.category !== editing.category || current.quantity !== editing.quantity) {
            throw new Error('This shopping item changed. Review the latest version before saving.')
          }
          return updateShopping(s, current.id, draft)
        }, 'Shopping item updated.')} />}
  </>
}
