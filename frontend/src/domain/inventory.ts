export const categories = {
  pantry: 'Food & Pantry',
  beauty: 'Beauty & Skincare',
  essentials: 'Daily Essentials',
  other: 'Other',
} as const

export type Category = keyof typeof categories
export const categoryKeys = Object.keys(categories) as Category[]

export const detectable = {
  apple: 'pantry', banana: 'pantry', egg: 'pantry', milk: 'pantry', rice: 'pantry', bread: 'pantry',
  sunscreen: 'beauty', moisturizer: 'beauty', serum: 'beauty', lipstick: 'beauty',
  shampoo: 'essentials', toothbrush: 'essentials',
} as const satisfies Record<string, Category>
export type DetectedClass = keyof typeof detectable

export type ExpiryKind = 'known' | 'unknown' | 'not_applicable'
export type ItemDraft = {
  name: string
  category: Category
  detectedClass?: DetectedClass
  detectionOrigin?: 'simulated' | 'onnx' | 'onnx_corrected' | 'manual'
  originalDetectedClass?: DetectedClass
  modelConfidence?: number
  quantity: number
  unit: string
  brand?: string
  image?: string
  purchasedOn: string
  expiryKind: ExpiryKind
  expiresOn?: string
  openedOn?: string
  paoMonths?: number
  lowStockAt?: number
  notes: string
}
export type Item = ItemDraft & { id: string; createdAt: string; updatedAt: string; demo?: boolean }
export type ShoppingDraft = { name: string; category: Category; quantity: number }
export type ShoppingItem = ShoppingDraft & {
  id: string; checked: boolean; purchased: boolean; sourceItemId?: string; demo?: boolean
}
export type Activity = { id: string; message: string; at: string; demo?: boolean }
export type Settings = { displayName: string; warningDays: number; inventoryView: 'grid' | 'list' }
export type AppState = {
  version: 1; inventory: Item[]; shopping: ShoppingItem[]; activity: Activity[]; settings: Settings
}

export const defaultSettings: Settings = { displayName: '', warningDays: 7, inventoryView: 'grid' }
export const emptyState = (): AppState => ({
  version: 1, inventory: [], shopping: [], activity: [], settings: { ...defaultSettings },
})

const dayMs = 86_400_000
export function localToday(now = new Date()) {
  return [now.getFullYear(), now.getMonth() + 1, now.getDate()]
    .map((part, index) => String(part).padStart(index ? 2 : 4, '0')).join('-')
}

function calendarDay(value: string) {
  return new Date(value + 'T00:00:00Z').getTime()
}

export function plusDays(value: string, days: number) {
  return new Date(calendarDay(value) + days * dayMs).toISOString().slice(0, 10)
}

export function plusMonths(value: string, months: number) {
  const [year, month, day] = value.split('-').map(Number)
  const target = new Date(Date.UTC(year, month - 1 + months, 1))
  const endOfMonth = new Date(Date.UTC(target.getUTCFullYear(), target.getUTCMonth() + 1, 0))
  target.setUTCDate(Math.min(day, endOfMonth.getUTCDate()))
  return target.toISOString().slice(0, 10)
}

export function dateLabel(value: string) {
  return new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' })
    .format(calendarDay(value))
}

export type ExpiryStatus = 'expired' | 'soon' | 'upcoming' | 'unknown' | 'not_applicable'
export const expiryLabels: Record<ExpiryStatus, string> = {
  expired: 'Expired', soon: 'Expiring soon', upcoming: 'Upcoming',
  unknown: 'No deadline', not_applicable: 'Not applicable',
}

export function deadline(item: ItemDraft, warningDays: number, today = localToday()) {
  const manufacturer = item.expiryKind === 'known' ? item.expiresOn : undefined
  const pao = item.openedOn && item.paoMonths ? plusMonths(item.openedOn, item.paoMonths) : undefined
  const usePao = Boolean(pao && (!manufacturer || pao < manufacturer))
  const date = usePao ? pao : manufacturer
  const days = date ? Math.round((calendarDay(date) - calendarDay(today)) / dayMs) : undefined
  const status: ExpiryStatus = days === undefined
    ? item.expiryKind === 'not_applicable' && !item.paoMonths ? 'not_applicable' : 'unknown'
    : days < 0 ? 'expired' : days <= warningDays ? 'soon' : 'upcoming'
  return { date, days, status, manufacturer, pao, source: date ? (usePao ? 'pao' : 'manufacturer') : undefined }
}

export const isLowStock = (item: Item) => item.lowStockAt !== undefined && item.quantity <= item.lowStockAt
export const titleCase = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

export type InventoryQuery = {
  search: string; category: 'all' | Category; status: 'all' | ExpiryStatus
  sort: 'updated' | 'purchase' | 'name' | 'quantity' | 'expiry'; warningDays: number
}
export function filterInventory(items: Item[], query: InventoryQuery) {
  const needle = query.search.trim().toLowerCase()
  return items.filter((item) =>
    (query.category === 'all' || item.category === query.category)
    && (query.status === 'all' || deadline(item, query.warningDays).status === query.status)
    && (!needle || [item.name, item.brand, item.notes, item.detectedClass, categories[item.category]].some(
      (field) => field?.toLowerCase().includes(needle))),
  ).sort((a, b) => {
    if (query.sort === 'name') return a.name.localeCompare(b.name)
    if (query.sort === 'quantity') return a.quantity - b.quantity || a.name.localeCompare(b.name)
    if (query.sort === 'expiry') return (deadline(a, query.warningDays).date ?? '9999')
      .localeCompare(deadline(b, query.warningDays).date ?? '9999')
    if (query.sort === 'purchase') return b.purchasedOn.localeCompare(a.purchasedOn)
    return b.updatedAt.localeCompare(a.updatedAt)
  })
}

export function validateItem(item: ItemDraft) {
  if (!item.name.trim() || !item.unit.trim()) return 'Enter an item name and unit.'
  if (!Number.isFinite(item.quantity) || item.quantity < 0) return 'Enter a quantity of zero or more.'
  if (!item.purchasedOn || !Number.isFinite(calendarDay(item.purchasedOn))) return 'Enter a valid purchase date.'
  if (item.expiryKind === 'known' && (!item.expiresOn || !Number.isFinite(calendarDay(item.expiresOn)))) {
    return 'Enter the expiration date or choose Unknown.'
  }
  if (item.openedOn && !Number.isFinite(calendarDay(item.openedOn))) return 'Enter a valid opened date.'
  if (item.paoMonths !== undefined && (!Number.isInteger(item.paoMonths) || item.paoMonths < 1 || item.paoMonths > 120)) {
    return 'Enter a PAO duration between 1 and 120 months.'
  }
  if (item.lowStockAt !== undefined && (!Number.isFinite(item.lowStockAt) || item.lowStockAt < 0)) {
    return 'Enter a non-negative low-stock threshold.'
  }
}

export function itemDraft(category: Category = 'pantry'): ItemDraft {
  return { name: '', category, detectionOrigin: 'manual', quantity: 1, unit: 'pcs', purchasedOn: localToday(), expiryKind: 'unknown', notes: '' }
}

function activity(state: AppState, message: string, demo?: boolean) {
  return [{ id: crypto.randomUUID(), message, at: new Date().toISOString(), demo }, ...state.activity].slice(0, 30)
}

export function addInventory(state: AppState, drafts: ItemDraft[]): AppState {
  if (!drafts.length) return state
  for (const item of drafts) {
    const error = validateItem(item)
    if (error) throw new Error(error)
  }
  const now = new Date().toISOString()
  const items = drafts.map((draft) => ({
    ...draft, name: draft.name.trim(), unit: draft.unit.trim(), id: crypto.randomUUID(), createdAt: now, updatedAt: now,
  }))
  const message = items.length === 1 ? `Added ${items[0].name}` : `Added ${items.length} inventory entries`
  return { ...state, inventory: [...items, ...state.inventory], activity: activity(state, message) }
}

export function editInventory(state: AppState, id: string, draft: ItemDraft, message?: string): AppState {
  const original = state.inventory.find((item) => item.id === id)
  if (!original) return state
  const error = validateItem(draft)
  if (error) throw new Error(error)
  const item = { ...original, ...draft, id, name: draft.name.trim(), unit: draft.unit.trim(), updatedAt: new Date().toISOString() }
  return {
    ...state, inventory: state.inventory.map((existing) => existing.id === id ? item : existing),
    activity: activity(state, message ?? `Updated ${item.name}`, item.demo),
  }
}

export function adjustInventory(state: AppState, id: string, delta: number, consumed = false): AppState {
  const item = state.inventory.find((candidate) => candidate.id === id)
  if (!item || (consumed && item.quantity === 0)) return state
  const quantity = Math.max(0, Math.round((item.quantity + delta) * 100) / 100)
  if (quantity === item.quantity) return state
  return editInventory(state, id, { ...item, quantity }, consumed ? `Marked ${item.name} as consumed` : `Adjusted ${item.name} stock`)
}

export function removeInventory(state: AppState, id: string): AppState {
  const item = state.inventory.find((candidate) => candidate.id === id)
  if (!item) return state
  return { ...state, inventory: state.inventory.filter((candidate) => candidate.id !== id), activity: activity(state, `Removed ${item.name}`, item.demo) }
}

export function addShopping(state: AppState, draft: ShoppingDraft, source?: Item): AppState {
  const name = draft.name.trim()
  if (!name || !Number.isFinite(draft.quantity) || draft.quantity <= 0) throw new Error('Enter a name and a positive quantity.')
  if (source && state.shopping.some((item) => item.sourceItemId === source.id && !item.purchased)) return state
  return {
    ...state, shopping: [{ ...draft, name, id: crypto.randomUUID(), checked: false, purchased: false,
      sourceItemId: source?.id, demo: source?.demo }, ...state.shopping],
  }
}

export function updateShopping(state: AppState, id: string, patch: Partial<ShoppingDraft & Pick<ShoppingItem, 'checked' | 'purchased'>>): AppState {
  return {
    ...state, shopping: state.shopping.map((item) => {
      if (item.id !== id) return item
      const updated = { ...item, ...patch }
      updated.name = updated.name.trim()
      if (!updated.name || !Number.isFinite(updated.quantity) || updated.quantity <= 0) throw new Error('Enter a name and a positive quantity.')
      if (patch.purchased === true) updated.checked = true
      return updated
    }),
  }
}

export function removeShopping(state: AppState, id: string): AppState {
  return { ...state, shopping: state.shopping.filter((item) => item.id !== id) }
}

export function resetSamples(state: AppState, load = true): AppState {
  const personal = state.inventory.filter((item) => !item.demo)
  const shopping = state.shopping.filter((item) => !item.demo)
  const history = state.activity.filter((entry) => !entry.demo)
  if (!load) return { ...state, inventory: personal, shopping, activity: history }
  const today = localToday()
  const now = new Date().toISOString()
  const examples: ItemDraft[] = [
    { ...itemDraft(), name: 'Oat milk', quantity: 1, unit: 'carton', expiryKind: 'known', expiresOn: plusDays(today, 3), lowStockAt: 1 },
    { ...itemDraft(), name: 'Bananas', detectedClass: 'banana', quantity: 4, expiryKind: 'known', expiresOn: plusDays(today, 5) },
    { ...itemDraft(), name: 'Jasmine rice', detectedClass: 'rice', unit: 'bag', expiryKind: 'known', expiresOn: plusDays(today, 90) },
    { ...itemDraft('beauty'), name: 'Daily sunscreen', detectedClass: 'sunscreen', unit: 'tube', openedOn: plusDays(today, -21), paoMonths: 6 },
    { ...itemDraft('beauty'), name: 'Hydrating serum', detectedClass: 'serum', unit: 'bottle', expiryKind: 'known', expiresOn: plusDays(today, -2) },
    { ...itemDraft('essentials'), name: 'Shampoo', detectedClass: 'shampoo', unit: 'bottle', lowStockAt: 1 },
    { ...itemDraft('essentials'), name: 'Toothbrush', detectedClass: 'toothbrush', expiryKind: 'not_applicable' },
  ]
  const samples = examples.map((item, i) => ({ ...item, id: `sample-${i}`, demo: true, createdAt: now, updatedAt: now }))
  return { ...state, inventory: [...personal, ...samples], shopping, activity: activity({ ...state, activity: history }, 'Loaded sample inventory', true) }
}
