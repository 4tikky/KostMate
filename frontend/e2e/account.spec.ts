import { expect, test, type Page } from '@playwright/test'
import type { ActivityRow, InventoryRow, Profile, ShoppingRow, WorkspaceChanges } from '../src/domain/supabase'

const API = 'http://127.0.0.1:54399'
const A = 'aaaaaaaa-1111-4111-8111-111111111111'
const B = 'bbbbbbbb-2222-4222-8222-222222222222'
const aEmail = 'alice@example.test'
const bEmail = 'bob@example.test'
const password = 'test-password-42'

type ProfileRow = Profile & { revision: number }
type Workspace = { profile: ProfileRow | null; inventory: InventoryRow[]; shopping: ShoppingRow[]; activity: ActivityRow[]; guest_import_ids: string[] }
const emptyWorkspace = (): Workspace => ({ profile: null, inventory: [], shopping: [], activity: [], guest_import_ids: [] })
const identity = (id: string) => id === A ? { email: aEmail, name: 'Alice' } : { email: bEmail, name: 'Bob' }
const user = (id: string) => ({
  id, email: identity(id).email, aud: 'authenticated', role: 'authenticated', app_metadata: {},
  user_metadata: { display_name: identity(id).name }, email_confirmed_at: '2026-12-10T00:00:00Z',
})
const session = (id: string) => {
  const encode = (value: object) => Buffer.from(JSON.stringify(value)).toString('base64url')
  const expiration = Math.floor(Date.now() / 1000) + 3600
  return {
    access_token: `${encode({ alg: 'HS256' })}.${encode({ sub: id, exp: expiration })}.fixture`,
    refresh_token: 'refresh-' + id, expires_in: 3600, expires_at: expiration, token_type: 'bearer', user: user(id),
  }
}

function apply<T extends { id: string }>(rows: T[], upsert: T[] = [], remove: string[] = []) {
  const next = new Map(rows.map((row) => [row.id, row]))
  for (const id of remove) next.delete(id)
  for (const row of upsert) next.set(row.id, row)
  return [...next.values()]
}

async function fixture(page: Page) {
  const records = { [A]: emptyWorkspace(), [B]: emptyWorkspace() }
  const state = { outage: false, stale: false, signup: '', recovery: '', updated: '', changes: [] as WorkspaceChanges[] }
  await page.route(API + '/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const headers = {
      'access-control-allow-origin': '*', 'access-control-allow-methods': 'GET, POST, PUT, OPTIONS',
      'access-control-allow-headers': '*',
    }
    const reply = (status: number, json?: unknown) => route.fulfill({ status, headers, json })
    if (request.method() === 'OPTIONS') return reply(204)
    const token = request.headers().authorization?.split(' ')[1]
    const owner = [A, B].find((id) => token === session(id).access_token
      || (token?.split('.')[1] && Buffer.from(token.split('.')[1], 'base64url').toString().includes(id)))
    const payload = request.postDataJSON()
    if (url.pathname === '/auth/v1/token') {
      if (payload.password !== password) return reply(400, { code: 'invalid_credentials', msg: 'Invalid login credentials' })
      return reply(200, session(payload.email === aEmail ? A : B))
    }
    if (url.pathname === '/auth/v1/signup') {
      state.signup = url.searchParams.get('redirect_to') ?? ''
      return reply(200, user(A))
    }
    if (url.pathname === '/auth/v1/recover') {
      state.recovery = url.searchParams.get('redirect_to') ?? ''
      return reply(200, {})
    }
    if (!owner) return reply(401, { code: '42501', message: 'Authentication required' })
    if (url.pathname === '/auth/v1/logout') return reply(204)
    if (url.pathname === '/auth/v1/user') {
      if (request.method() === 'PUT') state.updated = payload.password
      return reply(200, user(owner))
    }
    if (payload.p_owner !== owner) return reply(403, { code: '42501', message: 'Wrong owner' })
    const current = records[owner]
    if (url.pathname.endsWith('/kostmate_workspace')) return reply(200, current)
    if (!url.pathname.endsWith('/kostmate_apply')) return reply(404)
    if (state.outage) return route.abort('failed')
    if (state.stale) {
      state.stale = false
      if (current.profile) current.profile.revision++
      return reply(409, { code: 'PT409', message: 'Workspace changed' })
    }
    const changes: WorkspaceChanges = payload.p_changes
    state.changes.push(changes)
    const revision = (current.profile?.revision ?? 0) + 1
    current.profile = { display_name: identity(owner).name, warning_days: 7, inventory_view: 'grid',
      ...current.profile, ...changes.settings, revision }
    current.inventory = apply(current.inventory, changes.inventory_upsert, changes.inventory_delete)
    current.shopping = apply(current.shopping, changes.shopping_upsert, changes.shopping_delete)
    current.activity = apply(current.activity, changes.activity_upsert, changes.activity_delete)
    const rows = (changes.import_inventory ?? []).filter((row) => !row.demo && !current.guest_import_ids.includes(row.id)
      && !current.inventory.some(({ id }) => id === row.id))
    current.inventory.push(...rows)
    current.guest_import_ids.push(...rows.map((row) => row.id))
    return reply(200, { imported: rows.length, revision })
  })
  return { records, state }
}

async function login(page: Page, email = aEmail) {
  await page.goto('/login')
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password', { exact: true }).fill(password)
  await page.getByRole('button', { name: 'Sign in', exact: true }).click()
  await expect(page).toHaveURL(/\/dashboard$/)
}

function authLink(path: string, type: 'signup' | 'recovery') {
  const auth = session(A)
  return path + '#' + new URLSearchParams({
    access_token: auth.access_token, refresh_token: auth.refresh_token, expires_in: '3600', token_type: 'bearer', type,
  })
}

test('mock Supabase: protected account, signup, verification callback and password recovery', async ({ page }) => {
  const { state } = await fixture(page)
  await page.goto('/account')
  await expect(page).toHaveURL(/\/login$/)
  await page.getByLabel('Email').fill(aEmail)
  await page.getByLabel('Password').fill('invalid-password')
  await page.getByRole('button', { name: 'Sign in' }).click()
  await expect(page.getByRole('alert')).toContainText('Invalid login credentials')

  await page.getByRole('link', { name: 'Create an account' }).click()
  await page.getByLabel('Display name').fill('Alice')
  await page.getByLabel('Email').fill(aEmail)
  await page.getByLabel('Password').fill(password)
  await page.getByRole('button', { name: 'Create an account' }).click()
  await expect(page.getByRole('status')).toContainText('Check your email')
  expect(state.signup).toMatch(/\/auth\/callback$/)

  await page.goto(authLink('/auth/callback', 'signup'))
  await expect(page.getByRole('heading', { name: 'Hi, Alice!' })).toBeVisible()
  await page.getByRole('link', { name: 'Account', exact: true }).click()
  await expect(page.getByText(/Email verified/)).toBeVisible()
  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page.getByText('Guest · Saved on this device')).toBeVisible()
  await page.goto('/reset-password')
  await expect(page.getByRole('alert')).toContainText('Open the recovery link')
  await page.getByRole('link', { name: 'request a new link' }).click()
  await page.getByLabel('Email').fill(aEmail)
  await page.getByRole('button', { name: 'Send reset link' }).click()
  await expect(page.getByRole('status')).toContainText('receive a password reset link')
  expect(state.recovery).toMatch(/\/reset-password$/)
  await page.goto(authLink('/reset-password', 'recovery'))
  await expect(page.getByLabel('New password')).toBeVisible()
  await page.reload()
  await page.getByLabel('New password').fill('changed-password')
  await page.getByRole('button', { name: 'Save new password' }).click()
  await expect(page).toHaveURL(/\/account$/)
  expect(state.updated).toBe('changed-password')
})

test('mock Supabase: guest import, persisted session, and account switching', async ({ page }) => {
  const { records, state } = await fixture(page)
  await page.goto('/dashboard')
  await expect(page.getByText('Guest · Saved on this device')).toBeVisible()
  await page.evaluate(() => {
    const personal = {
      id: 'guest-rice', name: 'Guest rice', category: 'pantry', detectedClass: 'rice', originalDetectedClass: 'bread',
      modelConfidence: .67, detectionOrigin: 'onnx_corrected', quantity: 1, unit: 'bag', purchasedOn: '2026-12-10',
      expiryKind: 'unknown', notes: '', image: 'data:image/webp;base64,fixture', createdAt: '2026-12-10T00:00:00.000Z',
      updatedAt: '2026-12-10T00:00:00.000Z',
    }
    localStorage.setItem('kostmate:v1', JSON.stringify({
      version: 1, inventory: [personal, { ...personal, id: 'sample-0', name: 'Sample rice', demo: true }],
      shopping: [], activity: [], settings: { displayName: '', warningDays: 7, inventoryView: 'grid' },
    }))
  })
  await login(page)
  await expect(page.getByText('This device has 1 item you can copy to this account.')).toBeVisible()
  expect(records[A].inventory).toHaveLength(0)
  await page.getByRole('button', { name: 'Review import' }).click()
  await page.getByRole('button', { name: 'Cancel' }).click()
  expect(records[A].inventory).toHaveLength(0)
  await page.getByRole('button', { name: 'Review import' }).click()
  await page.getByRole('button', { name: 'Import items' }).evaluate((element: HTMLButtonElement) => {
    element.click()
    element.click()
  })
  await expect(page.getByRole('status')).toContainText('Imported 1 guest item.')
  expect(state.changes).toHaveLength(1)
  expect(JSON.stringify(state.changes)).not.toContain('data:image')
  expect(records[A].inventory[0]).toMatchObject({
    detected_class: 'rice', original_detected_class: 'bread', detection_origin: 'onnx_corrected', model_confidence: .67,
  })
  await page.goto('/inventory')
  await expect(page.getByRole('button', { name: 'Guest rice', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Sample rice', exact: true })).toHaveCount(0)
  await page.reload()
  await expect(page.getByRole('button', { name: 'Guest rice', exact: true })).toBeVisible()
  await page.goto('/account')
  await expect(page.getByRole('button', { name: 'Review import' })).toHaveCount(0)
  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page.getByText('Guest · Saved on this device')).toBeVisible()
  await page.goto('/inventory')
  await expect(page.getByRole('button', { name: 'Sample rice', exact: true })).toBeVisible()
  await login(page, bEmail)
  await expect(page.getByRole('heading', { name: 'Hi, Bob!' })).toBeVisible()
  await page.goto('/inventory')
  await expect(page.getByRole('heading', { name: 'Your shelves are empty' })).toBeVisible()
  expect(records[B].inventory).toHaveLength(0)
})

test('mock Supabase: CRUD, preferences, shopping, failed writes and conflict retry', async ({ page }) => {
  const { records, state } = await fixture(page)
  await login(page)
  await page.goto('/inventory?add=1')
  const add = page.getByRole('dialog', { name: 'Add item' })
  await add.getByLabel('Item name').fill('Cloud oats')
  await add.getByLabel('Item photo').setInputFiles('public/images/kitchen.webp')
  await expect(add.getByAltText('Selected item')).toBeVisible()
  state.outage = true
  await add.getByRole('button', { name: 'Save item' }).click()
  await expect(add.getByRole('alert')).toContainText('could not be confirmed', { timeout: 15000 })
  expect(records[A].inventory).toHaveLength(0)
  expect(await page.evaluate(() => localStorage.getItem('kostmate:v1'))).toBeNull()
  state.outage = false
  await add.getByRole('button', { name: 'Save item' }).click()
  await expect(add).toBeHidden()
  expect(records[A].inventory[0].name).toBe('Cloud oats')
  expect(JSON.stringify(state.changes)).not.toContain('data:image')

  await page.reload()
  const card = page.locator('article').filter({ hasText: 'Cloud oats' })
  await expect(card.locator('img')).toBeVisible()
  state.stale = true
  await card.getByRole('button', { name: 'Increase Cloud oats quantity' }).click()
  await expect(page.getByRole('alert')).toContainText('changed on another device')
  await expect(card.getByText('1 pcs')).toBeVisible()
  await card.getByRole('button', { name: 'Increase Cloud oats quantity' }).click()
  await expect(card.getByText('2 pcs')).toBeVisible()

  await page.goto('/shopping-list')
  await page.getByRole('button', { name: 'Add shopping item', exact: true }).first().click()
  await page.getByRole('dialog').getByLabel('Item name').fill('Buy rice')
  await page.getByRole('button', { name: 'Save shopping item' }).click()
  await expect(page.getByText('Buy rice', { exact: true })).toBeVisible()
  await page.reload()
  await expect(page.getByText('Buy rice', { exact: true })).toBeVisible()

  await page.goto('/settings')
  await page.getByLabel('Display name').fill('Cloud Alice')
  await page.getByLabel('Expiry warning days').fill('12')
  await page.getByRole('button', { name: 'Save preferences' }).click()
  await expect(page.getByRole('status')).toContainText('Preferences saved')
  await page.reload()
  await expect(page.getByLabel('Display name')).toHaveValue('Cloud Alice')
  expect(records[A].profile?.warning_days).toBe(12)
  await page.goto('/inventory')
  await page.getByRole('button', { name: 'Cloud oats', exact: true }).click()
  await page.getByRole('button', { name: 'Delete', exact: true }).click()
  await page.getByRole('dialog', { name: 'Delete Cloud oats?' }).getByRole('button', { name: 'Delete' }).click()
  await expect(page.getByRole('heading', { name: 'Your shelves are empty' })).toBeVisible()
  expect(records[A].inventory).toHaveLength(0)
})

test('real browser inference with mock accounts: a scan sends only confirmed inventory fields', async ({ page }) => {
  const { state, records } = await fixture(page)
  await login(page)
  await page.goto('/scan?demo=1')
  await page.getByLabel('Choose image file').setInputFiles('public/images/kitchen.webp')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  await expect(page.locator('.detection-box').first()).toBeVisible({ timeout: 30000 })
  expect(state.changes).toHaveLength(0)
  await page.getByRole('button', { name: 'Add to Inventory' }).click()
  await expect(page.getByRole('heading', { name: 'Inventory', exact: true })).toBeVisible()
  expect(records[A].inventory.length).toBeGreaterThan(0)
  expect(records[A].inventory.every((row) => row.detection_origin === 'onnx' && row.model_confidence !== null)).toBe(true)
  expect(JSON.stringify(state.changes)).not.toContain('data:image')
})
