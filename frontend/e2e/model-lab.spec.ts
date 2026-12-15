import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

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

test('verified package runs and exports all three real models', async ({ page }, testInfo) => {
  const directory = process.env.KOSTMATE_MODEL_LAB_PACKAGE
  test.skip(!directory, 'Requires the original V2 graphs and verified local package receipt.')
  test.setTimeout(120_000)
  const requests: string[] = []
  page.on('request', request => requests.push(new URL(request.url()).pathname))
  await page.goto('/model-lab')
  await page.getByLabel('Verified V2 package').setInputFiles(
    ['model-lab-receipt.json', 'v2n_finetuned.onnx', 'v2s_comparison.onnx'].map(name => join(directory!, name)),
  )
  const models = ['V1 Nano', 'V2 Nano', 'V2 Small']
  for (const name of models) await expect(page.getByRole('checkbox', { name, exact: true })).toBeChecked()
  const last = page.getByRole('checkbox', { name: 'V2 Small', exact: true })
  await last.uncheck()
  await expect(last).not.toBeChecked()
  await last.check()
  await page.getByLabel('Photo', { exact: true }).setInputFiles(process.env.KOSTMATE_MODEL_LAB_SMOKE_IMAGE ?? 'public/images/kitchen.webp')
  await page.getByRole('button', { name: 'Run comparison' }).click()
  await expect(page.getByRole('button', { name: 'JSON', exact: true })).toBeVisible({ timeout: 90_000 })
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect.poll(() => page.workers().length).toBe(0)
  await page.getByRole('button', { name: '0.10', exact: true }).click()
  for (const name of models) {
    const panel = page.getByRole('region', { name })
    for (const label of ['Load and verify', 'Warm inference', 'Postprocessing']) {
      await expect(panel.getByText(label, { exact: true })).toBeVisible()
    }
    await expect(panel.locator('.lab-box').first()).toBeVisible()
    await expect(panel.locator('.lab-detections li').first()).toHaveText(/\S+ \d+(\.\d+)?%$/)
  }
  async function exportFile(format: string) {
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: format, exact: true }).click()])
    const destination = testInfo.outputPath(`comparison.${format.toLowerCase()}`)
    await download.saveAs(destination)
    return readFile(destination, 'utf8')
  }
  const report = JSON.parse(await exportFile('JSON'))
  const ids = ['v1_baseline', 'v2n_finetuned', 'v2s_comparison']
  expect(report.models.map((model: { id: string }) => model.id)).toEqual(ids)
  expect(new Set(report.models.map((model: { sha256: string }) => model.sha256)).size).toBe(3)
  expect(report.confidence).toBe(.10)
  await page.getByLabel('Ground-truth JSON').setInputFiles({
    name: 'annotation.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify({ imageSha256: report.image.sha256, source: 'Smoke test fixture', scope: 'diagnostic', boxes: [] })),
  })
  await expect(page.getByText(/unmatched predictions/)).toHaveCount(3)
  const csv = await exportFile('CSV')
  expect(csv).toContain('"false_positive"')
  for (const id of ids) expect(csv).toContain(`"${id}"`)
  expect(requests.filter(path => path.endsWith('.onnx'))).toEqual(['/models/kostmate-yolo26n.onnx'])
})
