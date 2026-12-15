import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { basename, resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { get } from 'node:http'
import { spawn } from 'node:child_process'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from '@playwright/test'

const [manifestPath, outputDir, mode, packagePath] = process.argv.slice(2)
if (!manifestPath || !outputDir || mode && mode !== '--model-lab') {
  throw new Error('Usage: node diagnostics/capture.mjs MANIFEST BROWSER_OUTPUT_DIR [--model-lab [VERIFIED_PACKAGE]]')
}
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'))
const assets = resolve(dirname(manifestPath), 'images')
const output = resolve(outputDir)
await mkdir(output, { recursive: true })
const port = 4190
const origin = `http://127.0.0.1:${port}`
const frontend = fileURLToPath(new URL('..', import.meta.url))
const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1',
  '--port', String(port), '--strictPort'], {
  cwd: frontend, stdio: 'inherit',
  env: { ...process.env, VITE_SUPABASE_URL: '', VITE_SUPABASE_PUBLISHABLE_KEY: '', VITE_SUPABASE_ANON_KEY: '', VITE_KOSTMATE_WEBGPU: '0' },
})
const ready = () => new Promise(resolveReady => {
  const request = get(origin, { agent: false, timeout: 1000 }, response => {
    response.resume()
    resolveReady(response.statusCode === 200)
  })
  request.on('error', () => resolveReady(false))
  request.on('timeout', () => request.destroy())
})
let browser
try {
  for (let retry = 0; ; retry++) {
    if (server.exitCode !== null || retry >= 100) throw new Error('Diagnostic Vite server failed to start.')
    if (await ready()) break
    await delay(200)
  }
  browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH })
  const page = await browser.newPage()
  await page.route(origin + '/__diagnostics', route => route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>KostMate Diagnostics</title>' }))
  const cases = new Map(manifest.cases.map(item => [item.id, item]))
  await page.route(origin + '/__diagnostic_image/*', route => {
    const item = cases.get(new URL(route.request().url()).pathname.split('/').at(-1))
    if (!item || item.image !== basename(item.image)) return route.fulfill({ status: 404 })
    return route.fulfill({ path: resolve(assets, item.image) })
  })
  if (mode && packagePath) {
    const names = new Set(['model-lab-receipt.json', 'v2n_finetuned.onnx', 'v2s_comparison.onnx'])
    await page.route(origin + '/__lab_model/*', route => {
      const name = new URL(route.request().url()).pathname.split('/').at(-1)
      if (!names.has(name)) return route.fulfill({ status: 404 })
      return route.fulfill({ path: resolve(packagePath, name) })
    })
  }
  await page.goto(origin + '/__diagnostics')
  for (const item of manifest.cases) {
    if (!/^[\w-]+$/.test(item.id)) throw new Error('Invalid case ID')
    if (mode) {
      const result = await page.evaluate(async ({ id, hasV2 }) => {
        const probe = await import('/diagnostics/lab-probe.ts')
        return probe.captureLab('/__diagnostic_image/' + id, hasV2)
      }, { id: item.id, hasV2: Boolean(packagePath) })
      if (result.imageSha256 !== item.sha256) throw new Error('Browser image bytes differ from the manifest.')
      await writeFile(resolve(output, item.id + '.input.f32'), Buffer.from(result.tensor, 'base64'))
      for (const model of result.predictions) {
        await writeFile(resolve(output, item.id + '.' + model.id + '.output.f32'), Buffer.from(model.output, 'base64'))
        delete model.output
      }
      delete result.tensor
      await writeFile(resolve(output, item.id + '.json'), JSON.stringify({ ...result, chromium: browser.version(), provider: 'wasm' }) + '\n')
      console.log('Captured Model Lab input and outputs for ' + item.id)
      continue
    }
    const { tensor, output: raw, ...result } = await page.evaluate(async (id) => {
      const probe = await import('/diagnostics/probe.ts')
      return probe.capture('/__diagnostic_image/' + id)
    }, item.id)
    if (result.imageSha256 !== item.sha256) throw new Error('Browser image bytes differ from the manifest.')
    await Promise.all([
      writeFile(resolve(output, item.id + '.input.f32'), Buffer.from(tensor, 'base64')),
      writeFile(resolve(output, item.id + '.output.f32'), Buffer.from(raw, 'base64')),
      writeFile(resolve(output, item.id + '.json'), JSON.stringify({ ...result, chromium: browser.version(), provider: 'wasm' }) + '\n'),
    ])
    console.log('Captured browser tensors and worker detections for ' + item.id)
  }
} finally {
  try { await browser?.close() }
  finally { server.kill() }
}
