import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import { expect, test } from '@playwright/test'

const vercel = JSON.parse(readFileSync('vercel.json', 'utf8')) as {
  rewrites: { source: string; destination: string }[]
}
const routes = [
  '/', '/dashboard', '/scan', '/model-lab', '/inventory', '/expiry', '/shopping-list', '/settings', '/about',
  '/account', '/login', '/register', '/auth/callback', '/forgot-password', '/reset-password',
]
const model = '/models/kostmate-yolo26n.onnx'
const builtAssets = readdirSync('dist/assets').map((file) => '/assets/' + file)

const rewrites = new Map(vercel.rewrites.map(({ source, destination }) => [source, destination]))

test('production routes serve the app shell; Vercel rules leave asset paths alone', async ({ request }) => {
  expect([...rewrites.keys()].sort()).toEqual(routes.filter(path => path !== '/').sort())
  await Promise.all(routes.map(async (path) => {
    if (path !== '/') expect(rewrites.get(path), path).toBe('/index.html')
    const response = await request.get(path, { headers: { Accept: 'text/html' } })
    expect(response.ok(), path).toBe(true)
    expect(response.headers()['content-type']).toContain('text/html')
    expect(await response.text()).toMatch(/<div id="root"><\/div>/)
  }))
  for (const path of [model, '/models/missing.onnx', '/assets/missing.wasm', '/images/kitchen.webp', ...builtAssets]) {
    expect(rewrites.has(path), path).toBe(false)
  }
  for (const path of ['/models/missing.onnx', '/assets/missing.wasm', '/assets/missing.js']) {
    const response = await request.get(path, { headers: { Accept: 'application/octet-stream' } })
    expect(response.status(), path).toBe(404)
  }
  const image = await request.get('/images/kitchen.webp')
  expect(image.headers()['content-type']).toContain('image/webp')
})

test('production build keeps the original ONNX bytes and runs a guest scan on WASM', async ({ page, request }) => {
  test.setTimeout(60000)
  const artifact = await request.get(model)
  expect(artifact.ok()).toBe(true)
  expect(artifact.headers()['content-type']).not.toContain('text/html')
  expect(createHash('sha256').update(await artifact.body()).digest('hex'))
    .toBe('82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff')

  const errors: string[] = []
  const runtimeResponses = new Map<string, { status: number; mime?: string }>()
  const workers: string[] = []
  const requests: string[] = []
  page.on('request', request => requests.push(new URL(request.url()).pathname))
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()) })
  page.on('pageerror', error => errors.push(error.message))
  page.on('worker', worker => workers.push(new URL(worker.url()).pathname))
  page.on('response', response => {
    const path = new URL(response.url()).pathname
    if (path.endsWith('.wasm') || path.endsWith('.js') || path.endsWith('.mjs')) {
      runtimeResponses.set(path, { status: response.status(), mime: response.headers()['content-type'] })
    }
  })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/scan?demo=1')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  const overlay = page.locator('.detection-box').first()
  await expect(overlay).toBeVisible({ timeout: 30000 })
  expect(workers.some(path => /\/assets\/inference\.worker-.+\.js$/.test(path))).toBe(true)
  expect([...runtimeResponses].some(([path, response]) =>
    path.endsWith('.wasm') && response.status === 200 && response.mime?.includes('application/wasm'))).toBe(true)
  expect([...runtimeResponses].some(([path, response]) =>
    path.includes('/inference.worker-') && response.mime?.includes('javascript'))).toBe(true)

  const box = await overlay.boundingBox()
  const image = await page.locator('.preview-frame img').boundingBox()
  if (!box || !image) throw new Error('Expected both the preview and its detection overlay.')
  // Confirm CSS placement against the Phase 6 reference on the same sample.
  const reference = JSON.parse(readFileSync('../reports/phase6/browser_comparison.json', 'utf8'))
  const modelBox = reference.matched[0].chromium_xyxy_px as number[]
  const rendered = [
    (box.x - image.x) / image.width, (box.y - image.y) / image.height,
    (box.x + box.width - image.x) / image.width, (box.y + box.height - image.y) / image.height,
  ]
  rendered.forEach((value, i) => {
    expect(Math.abs(value - modelBox[i] / (i % 2 === 0 ? reference.original_size.width : reference.original_size.height))).toBeLessThan(.015)
  })

  const threshold = page.getByRole('slider', { name: /Confidence threshold/ })
  await threshold.press('End')
  await expect(page.getByText('0 entries', { exact: true })).toBeVisible()
  await expect(overlay).toHaveCount(0)
  await threshold.press('Home')
  await expect(overlay).toBeVisible()
  await page.getByRole('button', { name: 'Add to Inventory' }).click()
  await expect(page).toHaveURL(/\/inventory$/)
  await expect(page.getByRole('button', { name: 'Banana', exact: true }).first()).toBeVisible()
  await expect(page.getByRole('navigation', { name: 'Mobile workspace' })).toBeVisible()
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  expect(requests.filter(path => path.endsWith('.onnx'))).toEqual([model])
  expect(requests.some(path => /ModelLab-|v2n_finetuned|v2s_comparison|model-lab-receipt/.test(path))).toBe(false)
  expect(errors).toEqual([])
})

test('production screens open directly at desktop and narrow mobile widths', async ({ page }) => {
  test.setTimeout(60000)
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()) })
  for (const width of [1280, 320]) {
    await page.setViewportSize({ width, height: 840 })
    for (const route of routes) {
      await page.goto(route)
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      const links = await page.locator('a[href]').evaluateAll((anchors) => anchors
        .map((anchor) => new URL((anchor as HTMLAnchorElement).href))
        .filter((url) => url.origin === location.origin)
        .map((url) => ({
          path: url.pathname,
          missingTarget: url.pathname === location.pathname && Boolean(url.hash)
            && !document.getElementById(decodeURIComponent(url.hash.slice(1))),
        })))
      for (const link of links) {
        expect(routes, `link on ${route}`).toContain(link.path)
        expect(link.missingTarget, `fragment on ${route}`).toBe(false)
      }
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth), { message: route })
        .toBe(width)
    }
  }
  await page.goto('/dashboard')
  await expect(page.getByRole('heading', { name: 'Welcome to KostMate' })).toBeVisible()
  await page.keyboard.press('Tab')
  const skip = page.getByRole('link', { name: 'Skip to content' })
  await expect(skip).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('main')).toBeFocused()
  expect(errors).toEqual([])
})
