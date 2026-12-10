import { ArrowUpRight, Boxes, ScanLine } from 'lucide-react'
import { CategoryIcon, PageHeading } from '../components/ui'
import { categories, detectable, titleCase, type Category } from '../domain/inventory'
import { datasetSources, projectMetrics, validationMetrics } from '../domain/project'

export function About() {
  return <>
    <PageHeading title="About KostMate" detail="A university Computer Vision project for everyday student living." />
    <div className="section-stack about-stack">
      <section className="card panel"><h2>Know what you have. Use what you own.</h2>
        <p>KostMate puts your groceries, skincare, and essentials in one inventory. Add items, record product dates, and make a shopping list before you head out.</p>
      </section>
      <section className="card panel"><h2><ScanLine size={22} /> Computer Vision workflow</h2>
        <p>The project fine-tuned YOLO26n, a lightweight single-stage object detector, for 12 inventory classes and validated an ONNX export with ONNX Runtime. The scanner runs the exported model locally in your browser.</p>
        <div className="about-counts">
          <div><strong>5,537</strong><span>Images</span></div>
          <div><strong>10,067</strong><span>Bounding boxes</span></div>
          <div><strong>12</strong><span>Classes</span></div>
          <div><strong>5</strong><span>Sources</span></div>
        </div>
      </section>
      <section className="card panel"><h2>Model evaluation</h2>
        <p>Dataset split: 3,832 training images, 887 validation images, and 818 test images.</p>
        <h3>Validation split</h3>
        <div className="metric-grid inside">
          {validationMetrics.map(([key, value]) => <div key={key}><strong>{value}</strong><span>{key}</span></div>)}
        </div>
        <h3>Held-out test split</h3>
        <div className="metric-grid inside">
          {projectMetrics.map(([key, value]) => <div key={key}><strong>{value}</strong><span>{key}</span></div>)}
        </div>
        <p className="form-hint">Accuracy values come from the reported Phase 3 results. The scanner measures browser runtime separately on your device.</p>
      </section>
      <section className="card panel"><h2><Boxes size={22} /> Supported classes</h2>
        <div className="supported-grid">
          {(['pantry', 'beauty', 'essentials'] as Category[]).map((key) => <div key={key}>
            <CategoryIcon category={key} /><h3>{categories[key]}</h3>
            <p>{Object.entries(detectable).filter(([, category]) => category === key).map(([name]) => titleCase(name)).join(', ')}</p>
          </div>)}
        </div>
      </section>
      <section className="card panel"><h2>Dataset attribution</h2>
        <p>The approved dataset combines these Roboflow Universe sources. Consult each project for its attribution and licensing terms.</p>
        <ul className="attribution-list">{datasetSources.map(([label, href]) => <li key={href}><a href={href} target="_blank" rel="noreferrer">{label} <ArrowUpRight size={15} /></a></li>)}</ul>
      </section>
      <section className="card panel"><h2>Model and date limitations</h2>
        <p>The model identifies visual categories. Your entries supply expiration dates and period-after-opening information. Product safety, exact brand, and remaining contents require other evidence.</p>
        <p>Some public labels and augmentation or capture-session relationships remain unverified. Class imbalance affects results. Lipstick and toothbrush were weaker classes on the held-out test. The model has had limited real-world evaluation in student boarding houses.</p>
      </section>
    </div>
  </>
}
