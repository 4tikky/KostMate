import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { CloudInventoryRepository, WorkspaceConflict } from './domain/cloud-repository'
import { emptyState, type AppState } from './domain/inventory'
import { LocalInventoryRepository, type InventoryRepository } from './domain/repository'

type Store = {
  state: AppState
  loading: boolean
  cloud: boolean
  readError: string
  refresh: () => Promise<boolean>
  guestIds: string[]
  importGuest: (ids: readonly string[]) => Promise<boolean>
  change: (operation: (state: AppState) => AppState, message?: string) => Promise<boolean>
}
type Toast = { text: string; error?: boolean }
const StoreContext = createContext<Store | null>(null)

export function StoreProvider({ children, repository }: { children: ReactNode; repository?: InventoryRepository }) {
  const [guest] = useState(() => new LocalInventoryRepository(window.localStorage))
  const adapter = repository ?? guest
  const cloud = adapter instanceof CloudInventoryRepository ? adapter : undefined
  const current = useRef(emptyState())
  const ready = useRef(false)
  const live = useRef(false)
  const tail = useRef(Promise.resolve())
  const [state, setState] = useState(current.current)
  const [loading, setLoading] = useState(true)
  const [toast, setToast] = useState<Toast>()
  const [toastHost, setToastHost] = useState<HTMLElement>(document.body)
  useLayoutEffect(() => {
    setToastHost(toast?.error ? document.querySelector<HTMLElement>('dialog[open]') ?? document.body : document.body)
  }, [toast])
  const [readError, setReadError] = useState('')
  const [guestIds, setGuestIds] = useState<string[]>([])
  const timer = useRef<number>(undefined)

  const notify = useCallback((text: string, error = false) => {
    if (!live.current) return
    window.clearTimeout(timer.current)
    setToast({ text, error })
    timer.current = window.setTimeout(() => setToast(undefined), 5500)
  }, [])

  const queue = useCallback(<T,>(run: () => Promise<T>) => {
    const action = tail.current.then(run)
    tail.current = action.then(() => undefined, () => undefined)
    return action
  }, [])

  const load = useCallback(async () => {
    if (!live.current) return false
    try {
      const next = await adapter.load()
      if (!live.current) return false
      ready.current = true
      current.current = next
      setState(next)
      setReadError('')
      if (cloud?.photoWarning) notify(cloud.photoWarning, true)
      if (cloud) {
        // Corrupt or unavailable guest storage must not block cloud use.
        const local = await guest.load().catch(() => undefined)
        if (live.current) setGuestIds(local ? cloud.importable(local.inventory).map(({ id }) => id) : [])
      }
      return true
    } catch (error) {
      if (live.current) {
        ready.current = false
        setReadError(error instanceof Error ? error.message : 'Saved inventory could not be loaded.')
      }
      return false
    } finally {
      if (live.current) setLoading(false)
    }
  }, [adapter, cloud, guest, notify])

  const refresh = useCallback(() => queue(load), [queue, load])
  useEffect(() => {
    live.current = true
    void refresh()
    const onFocus = () => { void refresh() }
    if (cloud) window.addEventListener('focus', onFocus)
    return () => {
      live.current = false
      window.removeEventListener('focus', onFocus)
      window.clearTimeout(timer.current)
    }
  }, [cloud, refresh])

  async function failure(error: unknown) {
    if (error instanceof WorkspaceConflict) await load()
    notify(error instanceof Error && error.name !== 'QuotaExceededError'
      ? error.message : 'Storage is full or unavailable. Try a smaller image.', true)
    return false
  }

  const change: Store['change'] = (operation, message) => queue(async () => {
    if (!live.current) return false
    if (!ready.current) {
      notify(readError || 'Your inventory is still loading.', true)
      return false
    }
    try {
      const next = operation(current.current)
      if (next === current.current) { if (message) notify('Already up to date.'); return true }
      await adapter.save(next)
      if (!live.current) return false
      current.current = next
      setState(next)
      if (cloud?.photoWarning) notify(cloud.photoWarning, true)
      else if (message) notify(message)
      return true
    } catch (error) {
      return failure(error)
    }
  })

  const importGuest: Store['importGuest'] = (ids) => queue(async () => {
    if (!cloud || !live.current || !ready.current) return false
    try {
      const local = await guest.load()
      if (!live.current) return false
      const selected = new Set(ids)
      const count = await cloud.import(local.inventory.filter(({ id }) => selected.has(id)))
      const refreshed = await load()
      if (refreshed) notify(count === 1 ? 'Imported 1 guest item.' : `Imported ${count} guest items.`)
      return refreshed
    } catch (error) {
      return failure(error)
    }
  })

  return <StoreContext.Provider value={{ state, loading, cloud: Boolean(cloud), readError, refresh, guestIds, importGuest, change }}>
    {children}
    {toast && createPortal(
      <div className={`toast ${toast.error ? 'error' : ''}`} role={toast.error ? 'alert' : 'status'}>{toast.text}</div>,
      toastHost,
    )}
  </StoreContext.Provider>
}

export function useStore() {
  const store = useContext(StoreContext)
  if (!store) throw new Error('Inventory provider is missing.')
  return store
}
