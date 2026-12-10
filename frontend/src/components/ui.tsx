import { useEffect, useId, useRef, type ReactNode } from 'react'
import { Apple, Box, Droplet, House, PackageOpen, ScanLine, Sparkles, X } from 'lucide-react'
import { Link } from 'react-router-dom'
import { deadline, expiryLabels, type Category, type Item } from '../domain/inventory'

export const categoryIcons = { pantry: Apple, beauty: Sparkles, essentials: Droplet, other: Box }

export function Logo({ compact = false }: { compact?: boolean }) {
  return <Link className="logo" to="/" aria-label="KostMate home">
    <span className="logo-mark"><House size={20} strokeWidth={2} /><span /></span>
    {!compact && <span>Kost<span className="logo-accent">Mate</span></span>}
  </Link>
}

export function CategoryIcon({ category, size = 23 }: { category: Category; size?: number }) {
  const Icon = categoryIcons[category]
  return <span className={`category-icon ${category}`}><Icon size={size} strokeWidth={1.7} aria-hidden="true" /></span>
}

export function ItemVisual({ item }: { item: Item }) {
  return item.image ? <img className="item-photo" src={item.image} alt="" /> : <CategoryIcon category={item.category} />
}

export function ExpiryChip({ item, days }: { item: Item; days: number }) {
  const result = deadline(item, days)
  return <span className={`status-chip ${result.status}`}>
    <span className="status-dot" />{expiryLabels[result.status]}
  </span>
}

export function EmptyState({ title, detail, action }: { title: string; detail: string; action?: ReactNode }) {
  return <section className="card empty-state">
    <span className="empty-icon"><PackageOpen strokeWidth={1.5} size={30} /></span>
    <h2>{title}</h2><p>{detail}</p>{action}
  </section>
}

export function PageHeading({ title, detail, action }: { title: string; detail?: string; action?: ReactNode }) {
  return <header className="page-heading">
    <div><h1>{title}</h1>{detail && <p>{detail}</p>}</div>{action}
  </header>
}

export function ScanLink({ children = 'Scan an item' }: { children?: ReactNode }) {
  return <Link className="button primary" to="/scan"><ScanLine size={18} />{children}</Link>
}

export function Modal({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  const labelId = useId()
  useEffect(() => {
    const dialog = ref.current
    dialog?.showModal()
    return () => { if (dialog?.open) dialog.close() }
  }, [])
  return <dialog className="modal" ref={ref} aria-labelledby={labelId}
    onCancel={(event) => { event.preventDefault(); close() }}
    onClick={(event) => { if (event.target === event.currentTarget) close() }}>
    <div className="modal-inner">
      <header><h2 id={labelId}>{title}</h2><button type="button" className="icon-button" aria-label="Close dialog" onClick={close}><X size={20} /></button></header>
      {children}
    </div>
  </dialog>
}

export function Confirm({ title, detail, close, confirm, label = 'Delete', destructive = true }: {
  title: string; detail: string; close: () => void; confirm: () => void; label?: string; destructive?: boolean
}) {
  return <Modal title={title} close={close}>
    <p>{detail}</p>
    <div className="form-actions">
      <button autoFocus className="button secondary" onClick={close}>Cancel</button>
      <button className={`button ${destructive ? 'danger' : 'primary'}`} onClick={confirm}>{label}</button>
    </div>
  </Modal>
}
