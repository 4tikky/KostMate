import { lazy, StrictMode, Suspense } from 'react'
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
import { AuthProvider, Workspace } from './auth'
import { Account, AuthForm, EmailCallback } from './pages/Account'

const ModelLab = lazy(() => import('./pages/ModelLab').then(module => ({ default: module.ModelLab })))

createRoot(document.getElementById('root')!).render(
  <StrictMode><BrowserRouter><AuthProvider><Workspace><Routes>
    <Route path="/" element={<Landing />} />
    <Route path="/login" element={<AuthForm key="login" mode="login" />} />
    <Route path="/register" element={<AuthForm key="register" mode="register" />} />
    <Route path="/forgot-password" element={<AuthForm key="forgot" mode="forgot" />} />
    <Route path="/reset-password" element={<AuthForm key="reset" mode="reset" />} />
    <Route path="/auth/callback" element={<EmailCallback />} />
    <Route element={<Layout />}>
      <Route path="/account" element={<Account />} />
      <Route path="/dashboard" element={<Dashboard />} />
      <Route path="/model-lab" element={<Suspense fallback={<p role="status">Loading Model Comparison Lab…</p>}><ModelLab /></Suspense>} />
      <Route path="/scan" element={<Scanner />} />
      <Route path="/inventory" element={<Inventory />} />
      <Route path="/expiry" element={<Expiry />} />
      <Route path="/shopping-list" element={<Shopping />} />
      <Route path="/settings" element={<Settings />} />
      <Route path="/about" element={<About />} />
    </Route>
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes></Workspace></AuthProvider></BrowserRouter></StrictMode>,
)
