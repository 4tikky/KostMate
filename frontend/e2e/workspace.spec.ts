import { expect, test } from '@playwright/test'

test('creates, filters, edits, consumes and deletes persistent inventory', async ({ page }) => {
  await page.goto('/inventory')
  await page.getByRole('button', { name: 'Add item', exact: true }).first().click()
  let dialog = page.getByRole('dialog', { name: 'Add item' })
  await dialog.getByLabel('Item name').fill('Oat milk')
  await dialog.getByLabel('Quantity').fill('2')
  await dialog.getByLabel('Expiration information').selectOption('known')
  await dialog.getByLabel('Manufacturer expiration').fill('2020-12-31')
  await dialog.getByRole('button', { name: 'Save item' }).click()
  await expect(dialog).toBeHidden()
  await page.reload()
  await page.getByLabel('Filter items by name').fill('unknown')
  await expect(page.getByRole('heading', { name: 'No items match' })).toBeVisible()
  await page.getByRole('button', { name: 'Clear filters' }).click()
  await page.getByLabel('Expiry status filter').selectOption('expired')
  await page.getByRole('button', { name: 'Oat milk', exact: true }).click()
  dialog = page.getByRole('dialog', { name: 'Oat milk' })
  await dialog.getByRole('button', { name: 'Increase Oat milk quantity' }).click()
  await expect(dialog.getByText('3 pcs')).toBeVisible()
  await dialog.getByRole('button', { name: 'Mark as consumed' }).click()
  await expect(dialog.getByText('0 pcs')).toBeVisible()
  await dialog.getByRole('button', { name: 'Edit item' }).click()
  await page.getByRole('dialog', { name: 'Edit item' }).getByLabel('Item name').fill('Oat drink')
  await page.getByRole('button', { name: 'Save item' }).click()
  await page.getByRole('button', { name: 'Oat drink', exact: true }).click()
  await page.getByRole('button', { name: 'Delete', exact: true }).click()
  await page.getByRole('dialog', { name: 'Delete Oat drink?' }).getByRole('button', { name: 'Delete' }).click()
  await expect(page.getByRole('heading', { name: 'Your shelves are empty' })).toBeVisible()
})

test('mock service: reviews a scan, corrects its class, and saves once', async ({ page }) => {
  await page.route((url) => url.pathname.endsWith('/src/domain/onnx/browser-service.ts'), (route) => route.fulfill({
    contentType: 'application/javascript',
    body: `export const browserDetection = { async detect() { return [
      {id:'apple',name:'Apple',category:'pantry',quantity:1,detectedClass:'apple',originalDetectedClass:'apple',source:'onnx',confidence:.9},
      {id:'banana',name:'Banana',category:'pantry',quantity:1,detectedClass:'banana',originalDetectedClass:'banana',source:'onnx',confidence:.8}
    ] } }`,
  }))
  await page.goto('/')
  await page.getByRole('link', { name: 'Try Interactive Demo' }).click()
  await page.getByLabel('Choose image file').setInputFiles('public/images/kitchen.webp')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  const first = page.getByRole('region', { name: 'Review item 1' })
  await first.getByLabel('Detected class').selectOption('milk')
  await first.getByLabel('Quantity').fill('3')
  await page.getByRole('button', { name: 'Remove Banana detection' }).click()
  await page.getByRole('button', { name: 'Add missed item' }).click()
  await page.getByLabel('Item name', { exact: true }).last().fill('Hand towel')
  await page.getByRole('button', { name: 'Add to Inventory' }).evaluate((button) => {
    (button as HTMLButtonElement).click()
    ;(button as HTMLButtonElement).click()
  })
  await expect(page).toHaveURL(/\/inventory$/)
  await expect(page.getByText('3 pcs')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Milk', exact: true })).toHaveCount(1)
  await expect(page.getByRole('button', { name: 'Hand towel', exact: true })).toHaveCount(1)
  await expect(page.getByRole('button', { name: 'Banana', exact: true })).toHaveCount(0)
  await page.getByRole('button', { name: 'Milk', exact: true }).click()
  await expect(page.getByText('Corrected model prediction')).toBeVisible()
  await expect(page.getByText('apple · 90%')).toBeVisible()
})

test('mock service: ignores stale detections after replacing the image', async ({ page }) => {
  await page.route((url) => url.pathname.endsWith('/src/domain/onnx/browser-service.ts'), (route) => route.fulfill({
    contentType: 'application/javascript',
    body: `export const browserDetection = { async detect() {
      await new Promise(resolve => setTimeout(resolve, 700));
      window.__staleFixtureCompleted = true;
      return [{id:'stale', name:'Stale apple', category:'pantry', quantity:1, source:'onnx', confidence:.9}];
    } }`,
  }))
  await page.goto('/scan?demo=1')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  await page.getByLabel('Choose image file').setInputFiles('public/images/kitchen.webp')
  await expect(page.getByRole('button', { name: 'Detect objects' })).toBeEnabled()
  await page.waitForFunction(() => Boolean((window as Window & { __staleFixtureCompleted?: boolean }).__staleFixtureCompleted))
  await expect(page.getByText('Stale apple')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Add to Inventory' })).toBeDisabled()
})

test('mock service: empty detections stay empty', async ({ page }) => {
  await page.route((url) => url.pathname.endsWith('/src/domain/onnx/browser-service.ts'), (route) => route.fulfill({
    contentType: 'application/javascript', body: 'export const browserDetection = { async detect() { return [] } }',
  }))
  await page.goto('/scan?demo=1')
  await page.getByRole('button', { name: 'Detect objects' }).click()
  await expect(page.getByText('No objects were found', { exact: false })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Add to Inventory' })).toBeDisabled()
})

test('mobile navigation works and shopping purchases do not create inventory', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/dashboard')
  const navigation = page.getByRole('navigation', { name: 'Mobile workspace' })
  await expect(navigation.getByRole('link', { name: 'Scan', exact: true })).toBeVisible()
  await expect(page.getByRole('navigation', { name: 'Workspace', exact: true })).toBeHidden()
  await page.getByRole('button', { name: 'Load sample inventory' }).click()
  await expect(page.getByText('Loaded sample inventory', { exact: true })).toBeVisible()
  await navigation.getByRole('link', { name: 'Shopping' }).click()
  await page.getByRole('button', { name: 'Add Oat milk from low stock' }).click()
  await page.getByRole('checkbox', { name: 'Check Oat milk' }).check()
  await page.getByRole('checkbox', { name: 'Check Oat milk' }).uncheck()
  await page.getByRole('button', { name: 'Mark purchased' }).click()
  await expect(page.getByRole('heading', { name: 'Purchased', exact: true })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Purchased', exact: true })).toBeVisible()
  await navigation.getByRole('link', { name: 'Inventory', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Oat milk', exact: true })).toHaveCount(1)
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
})

test('expiry and PAO are editable and desktop navigation collapses', async ({ page }) => {
  await page.goto('/inventory?add=1')
  const form = page.getByRole('dialog', { name: 'Add item' })
  await form.getByLabel('Item name').fill('Face cream')
  await form.getByLabel('Category').selectOption('beauty')
  await form.getByLabel('Opened date').fill('2024-01-31')
  await form.getByLabel('PAO months').fill('1')
  await expect(form.getByText('Estimated period-after-opening deadline: Feb 29, 2024')).toBeVisible()
  await form.getByRole('button', { name: 'Save item' }).click()
  await page.getByRole('button', { name: 'Collapse sidebar' }).click()
  await expect(page.getByRole('button', { name: 'Expand sidebar' })).toBeVisible()
  await page.getByRole('link', { name: 'Expiry tracker' }).click()
  await expect(page.getByText('Feb 29, 2024 · Estimated PAO')).toBeVisible()
  await expect(page.getByText('Expired', { exact: true })).toBeVisible()
})
