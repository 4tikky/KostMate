import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import type { Session } from '@supabase/supabase-js'
import { CloudInventoryRepository } from './domain/cloud-repository'
import type { InventoryRepository } from './domain/repository'
import { supabase } from './domain/supabase'
import { StoreProvider } from './state'

const recoveryKey = 'kostmate:password-recovery'
function recoveryOwner() {
  try { return sessionStorage.getItem(recoveryKey) } catch { return null }
}
function rememberRecovery(owner?: string) {
  try {
    if (owner) sessionStorage.setItem(recoveryKey, owner)
    else sessionStorage.removeItem(recoveryKey)
  } catch { /* In-memory recovery continues if browser storage is unavailable. */ }
}

type Auth = {
  session: Session | null
  loading: boolean
  error: string
  recovery: boolean
  retry: () => void
  finishRecovery: () => void
}
const AuthContext = createContext<Auth | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [loading, setLoading] = useState(Boolean(supabase.client))
  const [error, setError] = useState('')
  const [recovery, setRecovery] = useState(recoveryOwner)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const client = supabase.client
    if (!client) return
    let live = true
    let observed = false
    const { data: { subscription } } = client.auth.onAuthStateChange((event, next) => {
      if (!live) return
      if (event === 'INITIAL_SESSION' && observed) return
      if (event !== 'INITIAL_SESSION') observed = true
      setSession(next)
      if (event === 'PASSWORD_RECOVERY' && next) {
        rememberRecovery(next.user.id)
        setRecovery(next.user.id)
      } else if (event === 'SIGNED_OUT' || (next && recoveryOwner() && recoveryOwner() !== next.user.id)) {
        rememberRecovery()
        setRecovery(null)
      }
      if (event !== 'INITIAL_SESSION') {
        setError('')
        setLoading(false)
      }
    })
    client.auth.getSession().then(({ data, error: sessionError }) => {
      if (!live || observed) return
      if (sessionError) setError('Could not restore your account session. Check your connection and retry.')
      else setSession(data.session)
      setLoading(false)
    }).catch(() => {
      if (!live || observed) return
      setError('Could not restore your account session. Check your connection and retry.')
      setLoading(false)
    })
    return () => { live = false; subscription.unsubscribe() }
  }, [attempt])

  return <AuthContext.Provider value={{
    session, loading, error, recovery: Boolean(session && session.user.id === recovery),
    retry: () => { setLoading(true); setError(''); setAttempt((n) => n + 1) },
    finishRecovery: () => { rememberRecovery(); setRecovery(null) },
  }}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error('Authentication provider is missing.')
  return auth
}

const unavailableWorkspace: InventoryRepository = {
  async load() { throw new Error('Inventory is unavailable until your account session is restored.') },
  async save() { throw new Error('Inventory is unavailable until your account session is restored.') },
}

export function Workspace({ children }: { children: ReactNode }) {
  const auth = useAuth()
  const { pathname } = useLocation()
  const owner = auth.session?.user.id
  const displayName: unknown = auth.session?.user.user_metadata.display_name
  const repository = useMemo(() => owner && supabase.client
    ? new CloudInventoryRepository(
        supabase.client, owner, typeof displayName === 'string' ? displayName.slice(0, 60) : '', window.localStorage,
      )
    : undefined, [owner, displayName])

  if ((auth.loading || auth.error) && (pathname === '/scan' || pathname === '/')) {
    return <StoreProvider key="pending-auth" repository={unavailableWorkspace}>
      {auth.error && <div className="card panel" role="alert">
        <p>{auth.error}</p><button className="button secondary" onClick={auth.retry}>Retry session</button>
      </div>}
      {children}
    </StoreProvider>
  }
  if (auth.loading) return <div className="auth-shell"><p className="card panel" role="status">Restoring your session…</p></div>
  if (auth.error) return <div className="auth-shell"><div className="card panel" role="alert">
    <p>{auth.error}</p><button className="button secondary" onClick={auth.retry}>Retry session</button>
  </div></div>
  return <StoreProvider key={owner ?? 'guest'} repository={repository}>{children}</StoreProvider>
}
