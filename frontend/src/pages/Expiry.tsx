import { CalendarClock, Settings2 } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { EmptyState, ExpiryChip, ItemVisual, PageHeading } from '../components/ui'
import { dateLabel, deadline, expiryLabels, type ExpiryStatus } from '../domain/inventory'
import { useStore } from '../state'

export function Expiry() {
  const { state } = useStore()
  const [params, setParams] = useSearchParams()
  const warningDays = state.settings.warningDays
  const value = params.get('status')
  const status = value && Object.hasOwn(expiryLabels, value) ? value as ExpiryStatus : 'all'
  const entries = state.inventory.filter((item) => item.quantity > 0).map((item) => ({ item, due: deadline(item, warningDays) }))
    .sort((a, b) => (a.due.date ?? '9999').localeCompare(b.due.date ?? '9999'))
  const visible = entries.filter(({ due }) => status === 'all' || status === due.status)

  return <>
    <PageHeading title="Expiry & PAO tracker" detail="Keep an eye on what needs using next."
      action={<Link className="button secondary" to="/settings"><Settings2 size={17} /> Reminder settings</Link>} />
    <div className="notice"><CalendarClock size={20} /><div><strong>{warningDays}-day warning window</strong>
      <p>Manufacturer dates come from your entries. Period-after-opening (PAO) dates are estimates from the opened date you enter. The earlier deadline is used when both are available.</p></div></div>
    <div className="filter-pills" aria-label="Filter deadlines">
      {(['all', ...Object.keys(expiryLabels)] as Array<'all' | ExpiryStatus>).map((key) => <button key={key} className="filter-pill"
        aria-pressed={status === key} onClick={() => setParams(key === 'all' ? {} : { status: key })}>
        {key === 'all' ? 'All items' : expiryLabels[key]}
        <span>{key === 'all' ? entries.length : entries.filter(({ due }) => due.status === key).length}</span>
      </button>)}
    </div>
    {!visible.length ? <EmptyState title={entries.length ? 'Nothing in this view' : 'No items to track yet'}
      detail={entries.length ? 'Choose another status to see your items.' : 'Record an expiration date or PAO when you add an item.'}
      action={<Link className="button primary" to="/inventory">View inventory</Link>} /> :
      <div className="card panel expiry-list">
        {visible.map(({ item, due }) => <Link className="data-row" to={`/inventory?item=${item.id}`} key={item.id}>
          <ItemVisual item={item} /><div><strong>{item.name}</strong><small>{due.date ? dateLabel(due.date) : 'No date recorded'}
            {due.source && ` · ${due.source === 'pao' ? 'Estimated PAO' : 'Manufacturer date'}`}</small></div>
          <ExpiryChip item={item} days={warningDays} />
        </Link>)}
      </div>}
    <p className="form-hint page-note">Use manufacturer guidance and your own judgment about product safety.</p>
  </>
}
