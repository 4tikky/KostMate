import { describe, expect, it, vi } from 'vitest'
import { detectionDraft, reviewDetections, SimulatedDetectionService } from '../src/domain/detection'
import {
  addInventory, addShopping, adjustInventory, deadline, editInventory, emptyState,
  filterInventory, isLowStock, itemDraft, localToday, plusMonths, removeInventory, removeShopping,
  resetSamples, updateShopping, type InventoryQuery,
} from '../src/domain/inventory'
import { LocalInventoryRepository } from '../src/domain/repository'

describe('calendar deadlines', () => {
  it('clamps month-end PAO in leap and non-leap years', () => {
    expect(plusMonths('2024-01-31', 1)).toBe('2024-02-29')
    expect(plusMonths('2025-01-31', 1)).toBe('2025-02-28')
    expect(plusMonths('2024-12-31', 2)).toBe('2025-02-28')
  })
  it('uses local date fields and calendar days through a DST boundary', () => {
    expect(localToday(new Date(2025, 2, 8, 23, 50))).toBe('2025-03-08')
    expect(deadline({ ...itemDraft(), expiryKind: 'known', expiresOn: '2025-03-10' }, 7, '2025-03-08').days).toBe(2)
  })
  it('chooses the earlier known deadline and preserves its source', () => {
    const item = { ...itemDraft('beauty'), expiryKind: 'known' as const, expiresOn: '2026-07-10', openedOn: '2026-04-30', paoMonths: 2 }
    expect(deadline(item, 7, '2026-06-30')).toMatchObject({ status: 'soon', source: 'pao', days: 0, date: '2026-06-30' })
    expect(deadline({ ...item, expiresOn: '2026-05-31' }, 7, '2026-06-30')).toMatchObject({ status: 'expired', source: 'manufacturer' })
  })
  it('distinguishes unknown and inapplicable expiry without inventing dates', () => {
    expect(deadline(itemDraft(), 7)).toMatchObject({ status: 'unknown', date: undefined })
    expect(deadline({ ...itemDraft(), expiryKind: 'not_applicable' }, 7).status).toBe('not_applicable')
    expect(deadline({ ...itemDraft(), paoMonths: 6 }, 7).date).toBeUndefined()
  })
})

describe('inventory and persistence', () => {
  it('creates, edits, adjusts, consumes and deletes entries', () => {
    const start = addInventory(emptyState(), [{ ...itemDraft(), name: ' Rice ', quantity: 2, lowStockAt: 1 }])
    const item = start.inventory[0]
    expect(item.name).toBe('Rice')
    const edited = editInventory(start, item.id, { ...item, name: 'Jasmine rice' })
    expect(edited.inventory[0]).toMatchObject({ id: item.id, name: 'Jasmine rice', createdAt: item.createdAt })
    const low = adjustInventory(edited, item.id, -1)
    expect(isLowStock(low.inventory[0])).toBe(true)
    const consumed = adjustInventory(low, item.id, -9, true)
    expect(consumed.inventory[0].quantity).toBe(0)
    expect(removeInventory(consumed, item.id).inventory).toHaveLength(0)
  })
  it('persists data and preferences across repository instances', async () => {
    const storage = new Map<string, string>()
    const storageAdapter = { getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, value: string) => storage.set(key, value) }
    const first = new LocalInventoryRepository(storageAdapter)
    const data = addInventory(await first.load(), [{ ...itemDraft('beauty'), name: 'Face cream' }])
    data.settings.warningDays = 10
    await first.save(data)
    expect(await new LocalInventoryRepository(storageAdapter).load()).toEqual(data)
  })
  it('combines name/brand search, category and expiry filters, and sorting', () => {
    const items = addInventory(emptyState(), [
      { ...itemDraft('beauty'), name: 'Serum', brand: 'Amber' },
      { ...itemDraft('beauty'), name: 'Lipstick', brand: 'Amber', quantity: 2 },
      { ...itemDraft(), name: 'Milk', brand: 'Amber', expiryKind: 'known', expiresOn: '2000-01-01' },
    ]).inventory
    const query: InventoryQuery = { search: ' AMBER ', category: 'beauty', status: 'unknown', sort: 'name', warningDays: 7 }
    expect(filterInventory(items, query).map((item) => item.name)).toEqual(['Lipstick', 'Serum'])
    expect(filterInventory(items, { ...query, category: 'all', status: 'expired' }).map((item) => item.name)).toEqual(['Milk'])
  })
  it('does not remove personal inventory when resetting samples', () => {
    const personal = addInventory(emptyState(), [{ ...itemDraft(), name: 'My rice' }])
    const loaded = resetSamples(personal)
    expect(loaded.inventory.some((item) => item.demo)).toBe(true)
    expect(resetSamples(loaded, false).inventory).toEqual(personal.inventory)
  })
})

describe('shopping and scanner', () => {
  it('deduplicates open low-stock additions and purchase does not add inventory', () => {
    const start = addInventory(emptyState(), [{ ...itemDraft(), name: 'Milk', quantity: 1, lowStockAt: 1 }])
    const item = start.inventory[0]
    const draft = { name: item.name, quantity: 2, category: item.category }
    const list = addShopping(start, draft, item)
    expect(addShopping(list, draft, item)).toBe(list)
    const id = list.shopping[0].id
    const checked = updateShopping(list, id, { checked: true })
    const unchecked = updateShopping(checked, id, { checked: false })
    expect(unchecked.shopping[0].checked).toBe(false)
    const finished = updateShopping(unchecked, id, { purchased: true })
    expect(finished.shopping[0]).toMatchObject({ purchased: true, checked: true })
    expect(finished.inventory).toEqual(start.inventory)
    expect(removeShopping(finished, id).shopping).toHaveLength(0)
  })
  it('filters simulated detections and keeps edited quantities and manual entries', async () => {
    vi.stubGlobal('window', globalThis)
    try {
      const data = await new SimulatedDetectionService().detect(new URL('https://example.test/sample.png'), {})
      const manual = { id: 'manual', name: 'Towel', category: 'other' as const, quantity: 2 }
      const reviewed = reviewDetections([data[0], { ...data[1], quantity: 3 }, data[3], manual], .9)
      expect(reviewed.map(detectionDraft).map((item) => [item.name, item.quantity]))
        .toEqual([['Apple', 1], ['Banana', 3], ['Towel', 2]])
    } finally { vi.unstubAllGlobals() }
  })
})
