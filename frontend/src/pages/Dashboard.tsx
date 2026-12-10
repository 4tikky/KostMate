import { ArrowDownRight, ArrowRight, CalendarClock, CircleAlert, Package, Plus, ShoppingBag, Timer } from 'lucide-react'
import { Link } from 'react-router-dom'
import { CategoryIcon, ExpiryChip, PageHeading, ScanLink } from '../components/ui'
import { categories, categoryKeys, dateLabel, deadline, isLowStock, resetSamples } from '../domain/inventory'
import { useStore } from '../state'
import { supabase } from '../domain/supabase'
import { GuestImport } from './Account'

export function Dashboard() {
  const { state, change, cloud } = useStore()
  const { inventory, settings, activity } = state
  const due = inventory.filter((item) => item.quantity > 0).map((item) => ({ item, result: deadline(item, settings.warningDays) }))
  const soon = due.filter(({ result }) => result.status === 'soon').length
  const expired = due.filter(({ result }) => result.status === 'expired').length
  const low = inventory.filter(isLowStock).length
  const upcoming = due.filter(({ result }) => result.date && result.status !== 'expired')
    .sort((a, b) => (a.result.date ?? '').localeCompare(b.result.date ?? '')).slice(0, 4)
  const metrics = [
    { label: 'Inventory items', value: inventory.length, icon: Package, color: 'sage', to: '/inventory' },
    { label: 'Expiring soon', value: soon, icon: Timer, color: 'butter', to: '/expiry?status=soon' },
    { label: 'Expired items', value: expired, icon: CircleAlert, color: 'peach', to: '/expiry?status=expired' },
    { label: 'Low stock', value: low, icon: ArrowDownRight, color: 'stone', to: '/shopping-list' },
  ]
  return <>
    <PageHeading title={settings.displayName ? `Hi, ${settings.displayName}!` : 'Welcome to KostMate'}
      detail="A little more clarity about what’s at home." action={<ScanLink />} />
    <div className="workspace-status">
      {cloud ? <Link className="text-link" to="/account">Signed in · Cloud workspace</Link> : <>
        <span>Guest · Saved on this device</span>
        {supabase.client && <Link className="text-link" to="/login">Sign in to sync</Link>}
      </>}
    </div>
    <GuestImport />
    <section className="dashboard-banner card">
      <div><h2>Make space for what matters.</h2><p>Catalog what’s on your shelves and use it while it’s fresh.</p>
        <div className="inline-actions">
          <Link className="button primary" to="/inventory?add=1"><Plus size={17} /> Add an item</Link>
          {!inventory.some((item) => item.demo) && <button className="button secondary"
            onClick={() => void change((current) => resetSamples(current), 'Sample inventory loaded.')}>Load sample inventory</button>}
        </div>
      </div>
      <img src="/images/kitchen.webp" alt="" />
    </section>
    <section className="stats-grid" aria-label="Inventory totals">
      {metrics.map(({ label, value, icon: Icon, color, to }) => <Link className="card stat-card" key={label} to={to}>
        <span className={`stat-icon ${color}`}><Icon size={21} strokeWidth={1.8} /></span><span><strong>{value}</strong><small>{label}</small></span>
      </Link>)}
    </section>
    <div className="dashboard-grid">
      <section className="card panel"><h2>By category</h2>
        {categoryKeys.filter((key) => key !== 'other' || inventory.some((item) => item.category === key)).map((key) => {
          const amount = inventory.filter((item) => item.category === key).length
          return <div className="category-row" key={key}><CategoryIcon category={key} size={17} /><div>
            <span>{categories[key]}</span><div className="progress-track"><span className={key} style={{ width: `${inventory.length ? amount / inventory.length * 100 : 0}%` }} /></div>
          </div><strong>{amount}</strong></div>
        })}
      </section>
      <section className="card panel"><div className="panel-heading"><h2>Upcoming deadlines</h2><Link className="text-link" to="/expiry">View all <ArrowRight size={15} /></Link></div>
        {upcoming.length ? upcoming.map(({ item, result }) => <Link to={`/inventory?item=${item.id}`} className="data-row" key={item.id}>
          <CategoryIcon category={item.category} size={17} /><div><strong>{item.name}</strong><small>{result.date && dateLabel(result.date)}</small></div>
          <ExpiryChip item={item} days={settings.warningDays} />
        </Link>) : <p className="panel-empty"><CalendarClock size={24} /> Add an expiration or opened date to see deadlines here.</p>}
      </section>
      <section className="card panel"><h2>Recent activity</h2>
        {activity.length ? activity.slice(0, 5).map((entry) => <div className="activity-row" key={entry.id}>
          <div><strong>{entry.message}</strong>{entry.demo && <span className="sample-label">Sample</span>}</div>
          <small>{new Date(entry.at).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}</small>
        </div>) : <p className="panel-empty">New inventory changes will appear here.</p>}
      </section>
      <section className="card panel"><h2>Quick actions</h2>
        <div className="quick-links">
          <Link to="/inventory?add=1"><Plus size={19} /> Add an item <ArrowRight size={15} /></Link>
          <Link to="/shopping-list"><ShoppingBag size={19} /> Open shopping list <ArrowRight size={15} /></Link>
        </div>
      </section>
    </div>
  </>
}
