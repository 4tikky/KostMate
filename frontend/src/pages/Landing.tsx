import { ArrowDown, ArrowRight, CalendarDays, Camera, CircleCheck, Clock3, Menu, PackageCheck, ScanLine, X } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../auth'
import { supabase } from '../domain/supabase'
import { CategoryIcon, Logo } from '../components/ui'
import { categories, type Category } from '../domain/inventory'
import { projectMetrics } from '../domain/project'

const collection: { category: Category; text: string }[] = [
  { category: 'pantry', text: 'Groceries, fresh food, and the staples you reach for every day.' },
  { category: 'beauty', text: 'Skincare favorites and makeup, from first open to last use.' },
  { category: 'essentials', text: 'The little things you always want to have on hand.' },
]
const steps = [
  { icon: Camera, title: 'Scan it', text: 'Take a photo or choose one from your camera roll.' },
  { icon: PackageCheck, title: 'Track it', text: 'Review the items, then save their quantities and dates.' },
  { icon: CalendarDays, title: 'Use it in time', text: 'See what’s running low and what needs using soon.' },
]

export function Landing() {
  const { session } = useAuth()
  const [menu, setMenu] = useState(false)
  return <div className="landing">
    <header className="public-header page-width">
      <Logo />
      <button className="icon-button public-menu" onClick={() => setMenu(!menu)} aria-expanded={menu} aria-controls="public-nav" aria-label={menu ? 'Close menu' : 'Open menu'}>
        {menu ? <X size={22} /> : <Menu size={22} />}
      </button>
      <nav className={`public-nav ${menu ? 'open' : ''}`} id="public-nav" aria-label="Main navigation">
        <a href="#categories" onClick={() => setMenu(false)}>Features</a><a href="#how" onClick={() => setMenu(false)}>How it works</a>
        <Link to="/about">About</Link>
        {supabase.client && <Link to={session ? "/account" : "/login"}>{session ? "Account" : "Sign in"}</Link>}
      </nav>
      <Link className="button primary header-cta" to="/dashboard">Get Started <ArrowRight size={16} /></Link>
    </header>
    <main>
      <section className="hero page-width">
        <div className="hero-copy">
          <div className="hero-kicker"><span /> MADE FOR STUDENT LIFE</div>
          <h1>Know what<br className="hero-break" /> you have.<br /><em>Use what<br className="hero-break" /> you own.</em></h1>
          <p>A little less guesswork for everyday living. Scan, organize, and keep track of your things in one cozy space.</p>
          <div className="hero-actions">
            <Link className="button primary" to="/dashboard">Get Started <ArrowRight size={18} /></Link>
            <Link className="button secondary" to="/scan?demo=1"><ScanLine size={18} />Try Interactive Demo</Link>
          </div>
        </div>
        <div className="hero-visual">
          <div className="hero-photo">
            <img src="/images/kitchen.webp" alt="Apples, bananas, oat milk and skincare on a sunlit kitchen counter" fetchPriority="high" />
            <span className="photo-corner tl" /><span className="photo-corner tr" />
            <span className="photo-corner bl" /><span className="photo-corner br" />
          </div>
          <div className="photo-note">
            <span className="note-icon"><Clock3 size={22} strokeWidth={1.8} /></span>
            <div><strong>Oat milk</strong><span>Use within 3 days</span></div>
          </div>
        </div>
      </section>
      <div className="hero-caption page-width"><a href="#categories"><ArrowDown size={15} /> Explore KostMate</a><span>Scan it. Track it. Never forget it.</span></div>

      <section className="categories-section" id="categories">
        <div className="page-width">
          <div className="section-heading"><h2>Everything in its place.</h2><p>From the pantry to your bathroom shelf.</p></div>
          <div className="category-strip">
            {collection.map(({ category, text }) => <article className={`collection-card ${category}`} key={category}>
              <div className="collection-photo" aria-hidden="true" />
              <div className="collection-copy"><CategoryIcon category={category} /><h3>{categories[category]}</h3><p>{text}</p></div>
            </article>)}
          </div>
        </div>
      </section>
      <section className="public-section page-width" id="how">
        <div className="section-heading centered"><h2>From snapshot to sorted.</h2><p>Make your own little inventory in three steps.</p></div>
        <div className="step-grid">
          {steps.map(({ icon: Icon, title, text }) => <article className="step-card" key={title}>
            <Icon size={27} strokeWidth={1.55} /><h3>{title}</h3><p>{text}</p>
          </article>)}
        </div>
      </section>
      <section className="feature-section">
        <div className="page-width feature-grid">
          <div className="feature-card">
            <ScanLine size={27} /><h2>A quicker way to add items.</h2>
            <p>The project’s YOLO26n detector recognizes 12 everyday object classes. Try browser-based detection with a sample image and review the suggested items.</p>
            <Link className="text-link" to="/scan?demo=1">Open the scan demo <ArrowRight size={16} /></Link>
          </div>
          <div className="feature-card">
            <CalendarDays size={27} /><h2>Make the most of what you own.</h2>
            <p>Enter an expiration date or a product’s period after opening. KostMate uses the earliest available deadline to help you plan.</p>
            <Link className="text-link" to="/expiry">Explore expiry tracking <ArrowRight size={16} /></Link>
          </div>
        </div>
      </section>
      <section className="public-section page-width model-section">
        <div className="section-heading"><h2>A university Computer Vision project.</h2>
          <p>YOLO26n held-out test results on the project’s approved public dataset.</p></div>
        <div className="metric-grid">
          {projectMetrics.map(([name, value]) => <div key={name}><strong>{value}</strong><span>{name}</span></div>)}
        </div>
        <Link to="/about" className="text-link"><CircleCheck size={17} /> See dataset sources and model limitations <ArrowRight size={16} /></Link>
      </section>
    </main>
    <footer className="public-footer"><div className="page-width footer-inner"><Logo /><span>Know what you have. Use what you own.</span><Link to="/about">About the project</Link></div></footer>
  </div>
}
