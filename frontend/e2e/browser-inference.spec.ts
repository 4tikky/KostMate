import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium, expect, test } from '@playwright/test'

const modelAvailable = existsSync('public/models/kostmate-yolo26n.onnx')
  && existsSync('public/models/kostmate-yolo26n.metadata.json')

test('actual browser inference: missing model reports an error without suggestions', async ({ page }) => {
  await page.route('**/models/kostmate-yolo26n.onnx', (route) => route.fulfill({ status: 404, body: '' }))
  await page.goto('/scan?demo=1')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  await expect(page.getByRole('alert')).toContainText('model unavailable')
  await expect(page.getByRole('button', { name: 'Add to Inventory' })).toBeDisabled()
  await expect(page.getByText('0 entries', { exact: true })).toBeVisible()
})

test('actual browser inference: recorded cold and warm scans on the supplied model', async ({ page, browser, browserName }, info) => {
  test.skip(!modelAvailable, 'The trained KostMate artifact and verified metadata are required')
  test.skip(browserName !== 'chromium', 'The browser benchmark records Chromium results')
  test.setTimeout(90_000)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/scan?demo=1')
  const payload = await page.evaluate(async () => {
    const url = '/src/domain/onnx/browser-service.ts'
    const { browserDetection } = await import(/* @vite-ignore */ url) as typeof import('../src/domain/onnx/browser-service')
    const sample = new URL('/images/kitchen.webp', location.origin)
    let coldTiming
    const cold = await browserDetection.detect(sample, { onTimings: (value) => { coldTiming = value } })
    let warmTiming
    const warm = await browserDetection.detect(sample, { onTimings: (value) => { warmTiming = value } })
    return { image: 'frontend/public/images/kitchen.webp', confidence: .25, cold, warm, coldTiming, warmTiming }
  })
  expect(payload.coldTiming).toMatchObject({ cold: true, provider: 'wasm' })
  expect(payload.warmTiming).toMatchObject({ cold: false, provider: 'wasm', modelDownloadMs: 0 })
  expect(payload.warm).toEqual(payload.cold)
  const externalRequests: string[] = []
  page.on('request', (request) => {
    if (!request.url().startsWith('blob:') && new URL(request.url()).origin !== new URL(page.url()).origin) {
      externalRequests.push(request.url())
    }
  })
  await page.getByLabel('Choose image file').setInputFiles('public/images/kitchen.webp')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  await expect(page.locator('.scan-timing')).toContainText('Warm scan')
  await expect(page.getByText(payload.warm.length + ' entries', { exact: true })).toBeVisible()
  expect(externalRequests).toEqual([])
  const preview = page.getByAltText('Selected image for scanning')
  const previewBox = await preview.boundingBox()
  const overlay = page.locator('.detection-box').first()
  if (payload.warm.length) {
    const box = await overlay.boundingBox()
    const expected = payload.warm[0].bounds
    expect(Math.abs((box!.x - previewBox!.x) / previewBox!.width - expected!.x)).toBeLessThan(.015)
    expect(Math.abs(box!.width / previewBox!.width - expected!.width)).toBeLessThan(.015)
  }
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  const bench = { ...payload, browser: browser.version(), browserType: chromium.name(), viewport: page.viewportSize() }
  const report = Buffer.from(JSON.stringify(bench, null, 2))
  await info.attach('actual-browser-inference', { body: report, contentType: 'application/json' })
  if (process.env.KOSTMATE_BROWSER_RESULT) writeFileSync(process.env.KOSTMATE_BROWSER_RESULT, report)
})

test('actual browser inference: portrait and square QA crops', async ({ page, browser }, info) => {
  test.skip(!modelAvailable, 'The trained KostMate artifact and verified metadata are required')
  test.setTimeout(90_000)
  await page.goto('/scan?demo=1')
  const cases = await page.evaluate(async () => {
    const url = '/src/domain/onnx/browser-service.ts'
    const { browserDetection } = await import(/* @vite-ignore */ url) as typeof import('../src/domain/onnx/browser-service')
    const photo = await (await fetch('/images/kitchen.webp')).blob()
    const output = []
    // Crops from the same approved illustration, solely for shape/parity checks.
    for (const [name, x, y, width, height] of [
      ['portrait', 0, 0, 640, 960], ['square', 0, 120, 840, 840],
    ] as const) {
      const bitmap = await createImageBitmap(photo, x, y, width, height)
      const canvas = new OffscreenCanvas(width, height)
      canvas.getContext('2d')!.drawImage(bitmap, 0, 0)
      bitmap.close()
      const blob = await canvas.convertToBlob({ type: 'image/png' })
      const image = new File([blob], name + '.png', { type: 'image/png' })
      let coldTiming, warmTiming
      const cold = await browserDetection.detect(image, { onTimings: (value) => { coldTiming = value } })
      const warm = await browserDetection.detect(image, { onTimings: (value) => { warmTiming = value } })
      output.push({ name, bytes: [...new Uint8Array(await blob.arrayBuffer())], cold, warm, coldTiming, warmTiming })
    }
    return output
  })
  for (const result of cases) {
    expect(result.warm).toEqual(result.cold)
    expect(result.warmTiming).toMatchObject({ provider: 'wasm', cold: false })
    expect(result.warm.every((row) => row.bounds && row.bounds.x >= 0 && row.bounds.y >= 0
      && row.bounds.x + row.bounds.width <= 1.00001 && row.bounds.y + row.bounds.height <= 1.00001)).toBe(true)
    const { bytes, name, ...details } = result
    const payload = Buffer.from(JSON.stringify({
      ...details, image: name + '.png', confidence: .25, browser: browser.version(), viewport: page.viewportSize(),
    }, null, 2))
    await info.attach(name + '-browser-inference', { body: payload, contentType: 'application/json' })
    const folder = process.env.KOSTMATE_PARITY_DIR
    if (folder) {
      mkdirSync(folder, { recursive: true })
      writeFileSync(join(folder, name + '.png'), Buffer.from(bytes))
      writeFileSync(join(folder, name + '.json'), payload)
    }
  }
})
