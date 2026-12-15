import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test('guest Model Lab runs the real baseline worker and refilters cached output', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 412, height: 820 })
  const requests: string[] = []
  page.on('request', request => requests.push(request.url()))
  await page.goto('/model-lab')
  await expect(page.getByRole('heading', { name: 'Model Comparison Lab' })).toBeVisible()
  await page.getByLabel('Photo', { exact: true }).setInputFiles('public/images/kitchen.webp')
  await page.getByRole('button', { name: 'Run comparison' }).click()
  const nano = page.getByRole('region', { name: 'V1 Nano' })
  await expect(nano.getByText('1 detection', { exact: true })).toBeVisible({ timeout: 45_000 })
  await expect(page.getByRole('region', { name: 'V2 Nano' }).getByRole('alert')).toContainText('verified local ONNX')
  await expect(page.getByRole('region', { name: 'V2 Small' }).getByRole('alert')).toContainText('verified local ONNX')
  await expect(nano.getByText('Warm inference')).toBeVisible()
  await page.getByRole('button', { name: '0.10', exact: true }).click()
  await expect(nano.getByText('2 detections', { exact: true })).toBeVisible()
  const [file] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSON', exact: true }).click()])
  const saved = testInfo.outputPath('comparison.json')
  await file.saveAs(saved)
  const result = JSON.parse(await readFile(saved, 'utf8'))
  expect(result.confidence).toBe(.10)
  expect(result.models[0].counts.banana).toBe(1)
  expect(result.image.sha256).toMatch(/^[a-f0-9]{64}$/)
  await page.getByLabel('Ground-truth JSON').setInputFiles({
    name: 'annotation.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify({ imageSha256: result.image.sha256, source: 'KostMate illustration',
      scope: 'diagnostic', boxes: [] })),
  })
  await expect(nano.getByText(/2 unmatched predictions/)).toBeVisible()
  const [csv] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'CSV', exact: true }).click()])
  const csvPath = testInfo.outputPath('comparison.csv')
  await csv.saveAs(csvPath)
  expect(await readFile(csvPath, 'utf8')).toContain('"false_positive"')
  expect(requests.filter(url => url.endsWith('.onnx')).map(url => new URL(url).pathname)).toEqual(['/models/kostmate-yolo26n.onnx'])
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(412)
})
