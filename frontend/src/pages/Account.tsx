import { useRef, useState, type FormEvent } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth'
import { Logo, Modal, PageHeading } from '../components/ui'
import { supabase } from '../domain/supabase'
import { useStore } from '../state'

const headings = {
  login: 'Sign in',
  register: 'Create an account',
  forgot: 'Reset your password',
  reset: 'Set a new password',
}
type Mode = keyof typeof headings

export function AuthForm({ mode }: { mode: Mode }) {
  const auth = useAuth()
  const navigate = useNavigate()
  const busy = useRef(false)
  const [pending, setPending] = useState(false)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const client = supabase.client
  if (auth.session && (mode === 'login' || mode === 'register')) {
    return <Navigate to={auth.recovery ? '/reset-password' : '/dashboard'} replace />
  }
  const needsRecovery = mode === 'reset' && !auth.recovery
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!client || busy.current || needsRecovery) return
    const values = new FormData(event.currentTarget)
    const email = String(values.get('email') ?? '').trim()
    const password = String(values.get('password') ?? '')
    busy.current = true
    setPending(true)
    setError('')
    setStatus('')
    try {
      if (mode === 'login') {
        const { error: result } = await client.auth.signInWithPassword({ email, password })
        if (result) throw result
        navigate('/dashboard', { replace: true })
      } else if (mode === 'register') {
        const { data, error: result } = await client.auth.signUp({
          email, password, options: {
            data: { display_name: String(values.get('displayName') ?? '').trim() },
            emailRedirectTo: new URL('/auth/callback', location.origin).href,
          },
        })
        if (result) throw result
        if (data.session) navigate('/dashboard', { replace: true })
        else setStatus('Check your email for a confirmation link, then sign in to your account.')
      } else if (mode === 'forgot') {
        const { error: result } = await client.auth.resetPasswordForEmail(email, {
          redirectTo: new URL('/reset-password', location.origin).href,
        })
        if (result) throw result
        setStatus('If an account exists for this email, you’ll receive a password reset link.')
      } else {
        const { error: result } = await client.auth.updateUser({ password })
        if (result) throw result
        auth.finishRecovery()
        navigate('/account', { replace: true })
      }
    } catch (reason) {
      setError(reason instanceof Error && reason.message !== 'Failed to fetch'
        ? reason.message : 'Could not reach the account service. Check your connection and try again.')
    } finally { busy.current = false; setPending(false) }
  }

  return <div className="auth-shell">
    <section className="card panel auth-panel">
      <Logo />
      <h1>{headings[mode]}</h1>
      {!client && <p role="status">{supabase.error || 'Cloud accounts are currently unavailable. You can use the workspace on this device.'}</p>}
      {client && needsRecovery && <p role="alert">Open the recovery link from your email, or <Link className="text-link" to="/forgot-password">request a new link</Link>.</p>}
      {client && !needsRecovery && <form className="auth-form" onSubmit={submit} aria-busy={pending}>
        {mode === 'register' && <label>Display name<input name="displayName" autoComplete="nickname" maxLength={60} /></label>}
        {mode !== 'reset' && <label>Email<input name="email" type="email" autoComplete="email" required /></label>}
        {mode !== 'forgot' && <label>{mode === 'reset' ? 'New password' : 'Password'}
          <input name="password" type="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            required minLength={mode === 'login' ? undefined : 8} />
        </label>}
        <button className="button primary" disabled={pending}>{pending ? 'Please wait…'
          : mode === 'forgot' ? 'Send reset link' : mode === 'reset' ? 'Save new password' : headings[mode]}</button>
      </form>}
      {error && <p role="alert">{error}</p>}
      {status && <p role="status">{status}</p>}
      <nav className="auth-links" aria-label="Account options">
        {client && mode === 'login' && <><Link to="/register">Create an account</Link><Link to="/forgot-password">Forgot password?</Link></>}
        {client && (mode === 'register' || mode === 'forgot') && <Link to="/login">Back to sign in</Link>}
        <Link to="/dashboard">Go to workspace</Link><Link to="/scan?demo=1">Try the scanner</Link>
      </nav>
    </section>
  </div>
}

export function EmailCallback() {
  const { session, recovery } = useAuth()
  if (recovery) return <Navigate to="/reset-password" replace />
  if (session) return <Navigate to="/dashboard" replace />
  return <div className="auth-shell"><section className="card panel auth-panel">
    <Logo /><h1>Email confirmation</h1>
    <p>Try signing in with your verified email. If your confirmation link expired, request a new confirmation by signing up again.</p>
    <Link className="button primary" to="/login">Sign in</Link>
  </section></div>
}

export function GuestImport() {
  const { guestIds, importGuest } = useStore()
  const [confirmedIds, setConfirmedIds] = useState<string[]>()
  const [working, setWorking] = useState(false)
  const inFlight = useRef(false)
  if (!confirmedIds && !guestIds.length) return null
  const count = (ids: string[]) => `${ids.length} ${ids.length === 1 ? 'item' : 'items'}`
  async function confirm() {
    if (inFlight.current || !confirmedIds) return
    inFlight.current = true
    setWorking(true)
    try { if (await importGuest(confirmedIds)) setConfirmedIds(undefined) }
    finally { inFlight.current = false; setWorking(false) }
  }
  return <section className="card panel guest-import">
    <h2>Import guest inventory</h2>
    <p>This device has {count(guestIds)} you can copy to this account.</p>
    <button className="button secondary" onClick={() => setConfirmedIds(guestIds)}>Review import</button>
    {confirmedIds && <Modal title={`Import ${count(confirmedIds)}?`} close={() => { if (!working) setConfirmedIds(undefined) }}>
      <p>Your guest inventory stays on this device. The import copies personal item details and detection provenance. Photos, sample items, shopping entries, and preferences stay in the guest workspace.</p>
      <div className="form-actions">
        <button className="button secondary" disabled={working} onClick={() => setConfirmedIds(undefined)}>Cancel</button>
        <button className="button primary" disabled={working} onClick={() => void confirm()}>{working ? 'Importing…' : 'Import items'}</button>
      </div>
    </Modal>}
  </section>
}

export function Account() {
  const { session } = useAuth()
  const { state, refresh, readError } = useStore()
  const [task, setTask] = useState<'refresh' | 'logout'>()
  const busy = useRef(false)
  const [error, setError] = useState('')
  const navigate = useNavigate()
  if (!session) return <Navigate to="/login" replace />
  async function run(action: 'refresh' | 'logout') {
    if (busy.current) return
    busy.current = true
    setTask(action)
    setError('')
    try {
      if (action === 'refresh') {
        if (!await refresh()) setError('Cloud refresh failed. Try again when connected.')
      } else {
        const result = await supabase.client?.auth.signOut({ scope: 'local' })
        if (result?.error) throw result.error
        navigate('/dashboard', { replace: true })
      }
    } catch {
      setError('Account action could not be completed. Check your connection and try again.')
    } finally { busy.current = false; setTask(undefined) }
  }
  return <>
    <PageHeading title="Account" detail={state.settings.displayName || session.user.email} />
    <div className="settings-stack">
      <section className="card panel">
        <h2>Cloud workspace</h2>
        <p>{session.user.email} · {session.user.email_confirmed_at ? 'Email verified' : 'Email confirmation pending'}</p>
        <p aria-live="polite">{task === 'refresh' ? 'Refreshing…' : readError ? 'Cloud data is unavailable.' : 'Cloud workspace connected.'}</p>
        <div className="inline-actions">
          <Link className="button secondary" to="/settings">Edit preferences</Link>
          <button className="button secondary" disabled={Boolean(task)} onClick={() => void run('refresh')}>Refresh cloud data</button>
          <button className="button subtle" disabled={Boolean(task)} onClick={() => void run('logout')}>{task === 'logout' ? 'Signing out…' : 'Sign out'}</button>
        </div>
        {error && <p role="alert">{error}</p>}
      </section>
      <GuestImport />
    </div>
  </>
}
