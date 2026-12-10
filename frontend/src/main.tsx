import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import '@fontsource/inter/latin-400.css'
import '@fontsource/inter/latin-500.css'
import '@fontsource/inter/latin-600.css'
import '@fontsource/plus-jakarta-sans/latin-500.css'
import '@fontsource/plus-jakarta-sans/latin-600.css'
import '@fontsource/plus-jakarta-sans/latin-700.css'
import '@fontsource/plus-jakarta-sans/latin-800.css'
import './styles.css'
import { Layout } from './components/Layout'
import { About } from './pages/About'
import { Dashboard } from './pages/Dashboard'
import { Expiry } from './pages/Expiry'
import { Inventory } from './pages/Inventory'
import { Landing } from './pages/Landing'
import { Scanner } from './pages/Scanner'
import { Settings } from './pages/Settings'
import { Shopping } from './pages/Shopping'
import { StoreProvider } from './state'

createRoot(document.getElementById('root')!).render(
  <StrictMode><BrowserRouter><StoreProvider><Routes>
    <Route path="/" element={<Landing />} />
    <Route element={<Layout />}>
      <Route path="/dashboard" element={<Dashboard />} />
      <Route path="/scan" element={<Scanner />} />
      <Route path="/inventory" element={<Inventory />} />
      <Route path="/expiry" element={<Expiry />} />
      <Route path="/shopping-list" element={<Shopping />} />
      <Route path="/settings" element={<Settings />} />
      <Route path="/about" element={<About />} />
    </Route>
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes></StoreProvider></BrowserRouter></StrictMode>,
)
