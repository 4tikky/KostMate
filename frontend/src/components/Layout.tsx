import { useEffect, useState, type FormEvent } from 'react'
import { CalendarClock, ChevronLeft, ChevronRight, CircleHelp, LayoutDashboard, Package, ScanLine, Search, Settings2, ShoppingBag, UserRound } from 'lucide-react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useStore } from '../state'
import { useAuth } from '../auth'
import { Logo } from './ui'

const links = [
  { to: '/dashboard', label: 'Overview', icon: LayoutDashboard },
  { to: '/scan', label: 'Scan item', icon: ScanLine },
  { to: '/inventory', label: 'Inventory', icon: Package },
  { to: '/expiry', label: 'Expiry tracker', icon: CalendarClock },
  { to: '/shopping-list', label: 'Shopping list', icon: ShoppingBag },
]
const mobileLinks = [
  { ...links[0], label: 'Home' }, links[2], { ...links[1], label: 'Scan' },
  { ...links[3], label: 'Expiry' }, { ...links[4], label: 'Shopping' },
]

export function Layout() {
  const [collapsed, setCollapsed] = useState(false)
  const [search, setSearch] = useState('')
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const { state, loading, readError, refresh } = useStore()
  const { session } = useAuth()
  const displayName = state.settings.displayName.trim()
  const current = [...links, { to: '/settings', label: 'Settings' }, { to: '/about', label: 'About' }, { to: '/account', label: 'Account' }]
    .find((link) => link.to === pathname)?.label

  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  function submit(event: FormEvent) {
    event.preventDefault()
    const searchParam = search.trim()
    navigate(searchParam ? `/inventory?q=${encodeURIComponent(searchParam)}` : '/inventory')
  }
  return <div className={`shell ${collapsed ? 'collapsed' : ''}`}>
    <a className="skip-link" href="#main-content">Skip to content</a>
    <aside className="sidebar">
      <div className="sidebar-top"><Logo compact={collapsed} /></div>
      <nav aria-label="Workspace" className="sidebar-nav">
        {links.map(({ to, label, icon: Icon }) => <NavLink key={to} to={to} title={label}>
          <Icon size={19} /><span>{label}</span>
        </NavLink>)}
      </nav>
      <nav className="sidebar-nav bottom-links" aria-label="Preferences">
        <NavLink to="/settings" title="Settings"><Settings2 size={19} /><span>Settings</span></NavLink>
        <NavLink to="/about" title="About"><CircleHelp size={19} /><span>About</span></NavLink>
        <button className="collapse-button" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setCollapsed(!collapsed)}>
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}<span>Collapse sidebar</span>
        </button>
      </nav>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <div className="mobile-logo"><Logo compact /></div><span className="breadcrumb">{current}</span>
        <form role="search" onSubmit={submit} className="top-search">
          <Search size={18} aria-hidden="true" /><input value={search} onChange={(event) => setSearch(event.target.value)}
            aria-label="Search inventory" placeholder="Search inventory…" />
        </form>
        <Link className="profile" to={session ? "/account" : "/settings"} aria-label={session ? "Account" : "Profile and settings"}>
          {displayName ? <span>{displayName.slice(0, 1).toUpperCase()}</span> : <UserRound size={18} />}
        </Link>
      </header>
      <main className="app-content" id="main-content" tabIndex={-1}>
        {readError && <div className="card panel workspace-error" role="alert">
          <p>{readError}</p><button className="button secondary" onClick={() => void refresh()}>Retry loading</button>
        </div>}
        {loading && pathname !== '/scan' && pathname !== '/account'
          ? <div className="card loading-panel" role="status">Loading your inventory…</div> : <Outlet />}
      </main>
    </div>
    <nav aria-label="Mobile workspace" className="bottom-nav">
      {mobileLinks.map(({ to, label, icon: Icon }) => <NavLink className={to === '/scan' ? 'mobile-scan' : ''} to={to} key={to}>
        <span><Icon size={21} /></span><small>{label}</small>
      </NavLink>)}
    </nav>
  </div>
}
