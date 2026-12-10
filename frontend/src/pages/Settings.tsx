import { useState, type FormEvent } from 'react'
import { ArrowRight, Save } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Confirm, PageHeading } from '../components/ui'
import { resetSamples, type Settings as Preferences } from '../domain/inventory'
import { useStore } from '../state'

export function Settings() {
  const { state, cloud } = useStore()
  return <PreferencesForm key={JSON.stringify(state.settings)} cloud={cloud} />
}

function PreferencesForm({ cloud }: { cloud: boolean }) {
  const { state, change } = useStore()
  const [draft, setDraft] = useState(state.settings)
  const [reset, setReset] = useState<'reset' | 'remove'>()
  const [saving, setSaving] = useState(false)
  const hasSamples = state.inventory.some((item) => item.demo) || state.shopping.some((item) => item.demo)
  async function save(event: FormEvent) {
    event.preventDefault()
    const warningDays = draft.warningDays
    if (!Number.isInteger(warningDays) || warningDays < 0 || warningDays > 365) return
    setSaving(true)
    await change((s) => {
      if (cloud && JSON.stringify(s.settings) !== JSON.stringify(state.settings)) {
        throw new Error('Preferences changed. Review the latest settings before saving.')
      }
      return { ...s, settings: { ...draft, displayName: draft.displayName.trim() } }
    }, 'Preferences saved.')
    setSaving(false)
  }
  return <>
    <PageHeading title="Settings" detail="Make KostMate feel like yours." />
    <div className="settings-stack">
      <section className="card panel"><h2>Workspace</h2>
        <p>{cloud ? 'Item details and preferences sync to your account. Photos stay on this device.' : 'Guest inventory is saved on this device.'}</p>
        <Link className="text-link" to={cloud ? '/account' : '/login'}>{cloud ? 'Manage account' : 'Sign in or create an account'} <ArrowRight size={16} /></Link>
      </section>
      <section className="card panel"><h2>Profile and preferences</h2>
        <form className="form-grid" onSubmit={save}>
          <label>Display name<input autoComplete="nickname" maxLength={60} value={draft.displayName} placeholder="Your name" onChange={(e) => setDraft({ ...draft, displayName: e.target.value })} /></label>
          <label>Expiry warning days<input type="number" min="0" max="365" step="1" required value={Number.isNaN(draft.warningDays) ? '' : draft.warningDays}
            onChange={(e) => setDraft({ ...draft, warningDays: e.target.valueAsNumber })} /></label>
          <label>Default inventory view<select value={draft.inventoryView} onChange={(e) => setDraft({ ...draft, inventoryView: e.target.value as Preferences['inventoryView'] })}>
            <option value="grid">Grid</option><option value="list">List</option>
          </select></label>
          <div className="wide form-actions"><button className="button primary" disabled={saving}><Save size={17} /> Save preferences</button></div>
        </form>
      </section>
      <section className="card panel"><h2>Sample inventory</h2>
        <p>Explore with example items marked “Sample”. Your personal items and preferences are kept separately.</p>
        <div className="inline-actions">
          <button className="button secondary" onClick={() => hasSamples ? setReset('reset') : void change((s) => resetSamples(s), 'Sample inventory loaded.')}>
            {hasSamples ? 'Reset sample inventory' : 'Load sample inventory'}
          </button>
          {hasSamples && <button className="button subtle" onClick={() => setReset('remove')}>Remove samples</button>}
        </div>
      </section>
      <section className="card panel"><h2>About KostMate</h2><p>Learn about this university project and its detection model.</p>
        <Link className="text-link" to="/about">Project details <ArrowRight size={16}/></Link>
      </section>
    </div>
    {reset && <Confirm title={reset === 'reset' ? 'Reset sample inventory?' : 'Remove sample inventory?'}
      detail="This clears sample items, sample shopping entries, and their activity. Your personal inventory stays available."
      label={reset === 'reset' ? 'Reset samples' : 'Remove samples'} close={() => setReset(undefined)}
      confirm={() => { void change((s) => resetSamples(s, reset === 'reset'), 'Sample inventory updated.').then((ok) => { if (ok) setReset(undefined) }) }} />}
  </>
}
