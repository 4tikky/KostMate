import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { emptyState, type AppState } from './domain/inventory'
import { LocalInventoryRepository, type InventoryRepository } from './domain/repository'

type Store = {
  state: AppState
  loading: boolean
  change: (operation: (state: AppState) => AppState, message?: string) => Promise<boolean>
}
type Toast = { text: string; error?: boolean }
const StoreContext = createContext<Store | null>(null)

export function StoreProvider({ children, repository }: { children: ReactNode; repository?: InventoryRepository }) {
  const [adapter] = useState(() => repository ?? new LocalInventoryRepository(window.localStorage))
  const current = useRef(emptyState())
  const tail = useRef(Promise.resolve())
  const [state, setState] = useState(current.current)
  const [loading, setLoading] = useState(true)
  const [toast, setToast] = useState<Toast>()
  const [readError, setReadError] = useState('')
  const timer = useRef<number>(undefined)

  const notify = useCallback((text: string, error = false) => {
    window.clearTimeout(timer.current)
    setToast({ text, error })
    timer.current = window.setTimeout(() => setToast(undefined), 4200)
  }, [])

  useEffect(() => {
    let live = true
    adapter.load().then((initial) => {
      if (live) { current.current = initial; setState(initial) }
    }).catch(() => {
      if (live) setReadError('Saved inventory could not be loaded. Reload to try again.')
    }).finally(() => { if (live) setLoading(false) })
    return () => { live = false; window.clearTimeout(timer.current) }
  }, [adapter])

  const change: Store['change'] = (operation, message) => {
    const action = tail.current.then(async () => {
      if (loading || readError) { notify(readError || 'Inventory is still loading.', true); return false }
      try {
        const next = operation(current.current)
        if (next === current.current) { if (message) notify('Already up to date.'); return true }
        await adapter.save(next)
        current.current = next
        setState(next)
        if (message) notify(message)
        return true
      } catch (error) {
        notify(error instanceof Error && error.name !== 'QuotaExceededError'
          ? error.message : 'Storage is full or unavailable. Try a smaller image.', true)
        return false
      }
    })
    tail.current = action.then(() => undefined)
    return action
  }

  return <StoreContext.Provider value={{ state, loading, change }}>
    {children}
    {readError && <div className="toast error" role="alert">{readError} <button className="text-link" onClick={() => window.location.reload()}>Reload</button></div>}
    {toast && <div className={`toast ${toast.error ? 'error' : ''}`} role={toast.error ? 'alert' : 'status'}>{toast.text}</div>}
  </StoreContext.Provider>
}

export function useStore() {
  const store = useContext(StoreContext)
  if (!store) throw new Error('Inventory provider is missing.')
  return store
}
