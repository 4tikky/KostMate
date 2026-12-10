import { emptyState, type AppState, type Item, type Settings, type ShoppingItem } from './inventory'
import type { InventoryRepository } from './repository'
import type { ActivityRow, InventoryRow, Profile, ShoppingRow, SupabaseClient, WorkspaceChanges } from './supabase'

export class WorkspaceConflict extends Error {
  constructor() { super('Your workspace changed on another device. Review the latest data before making this change again.') }
}

function inventoryRow(i: Item): InventoryRow {
  return {
    id: i.id, name: i.name, category: i.category, quantity: i.quantity, unit: i.unit, notes: i.notes,
    detected_class: i.detectedClass ?? null, detection_origin: i.detectionOrigin ?? null,
    original_detected_class: i.originalDetectedClass ?? null, model_confidence: i.modelConfidence ?? null,
    brand: i.brand ?? null, purchased_on: i.purchasedOn, expiry_kind: i.expiryKind,
    expires_on: i.expiryKind === 'known' ? i.expiresOn ?? null : null, opened_on: i.openedOn ?? null,
    pao_months: i.paoMonths ?? null, low_stock_at: i.lowStockAt ?? null,
    created_at: i.createdAt, updated_at: i.updatedAt, demo: i.demo === true,
  }
}

function inventoryItem(i: InventoryRow, image?: string): Item {
  return {
    id: i.id, name: i.name, category: i.category, quantity: i.quantity, unit: i.unit, notes: i.notes,
    detectedClass: i.detected_class ?? undefined, detectionOrigin: i.detection_origin ?? undefined,
    originalDetectedClass: i.original_detected_class ?? undefined, modelConfidence: i.model_confidence ?? undefined,
    brand: i.brand ?? undefined, purchasedOn: i.purchased_on, expiryKind: i.expiry_kind,
    expiresOn: i.expires_on ?? undefined, openedOn: i.opened_on ?? undefined,
    paoMonths: i.pao_months ?? undefined, lowStockAt: i.low_stock_at ?? undefined,
    createdAt: new Date(i.created_at).toISOString(), updatedAt: new Date(i.updated_at).toISOString(),
    demo: i.demo, image,
  }
}

function shoppingRow({ sourceItemId, demo, ...item }: ShoppingItem): ShoppingRow {
  return { ...item, source_item_id: sourceItemId ?? null, demo: demo === true }
}
function shoppingItem({ source_item_id, ...item }: ShoppingRow): ShoppingItem {
  return { ...item, sourceItemId: source_item_id ?? undefined }
}
function profile(s: Settings): Profile {
  return { display_name: s.displayName, warning_days: s.warningDays, inventory_view: s.inventoryView }
}

function diff<T extends { id: string }>(old: T[], next: T[]) {
  const before = new Map(old.map((row) => [row.id, JSON.stringify(row)]))
  const upsert = next.filter((row) => {
    const changed = before.get(row.id) !== JSON.stringify(row)
    before.delete(row.id)
    return changed
  })
  return { upsert, remove: [...before.keys()] }
}

export class CloudInventoryRepository implements InventoryRepository {
  private baseline?: AppState
  private revision = 0
  private imported = new Set<string>()
  private readonly photoKey: string
  photoWarning = ''

  constructor(
    private readonly client: SupabaseClient,
    private readonly owner: string,
    private readonly displayName: string,
    private readonly storage: Pick<Storage, 'getItem' | 'setItem'>,
  ) { this.photoKey = 'kostmate:account-photos:' + owner }

  private readPhotos(): Map<string, string> {
    const raw = this.storage.getItem(this.photoKey)
    return new Map(raw ? JSON.parse(raw) : [])
  }

  async load(): Promise<AppState> {
    const { data, error } = await this.client.rpc('kostmate_workspace', { p_owner: this.owner })
    if (error || !data) throw new Error('Cloud inventory could not be loaded. Check your connection or sign in again.')
    const initial = emptyState()
    const p = data.profile
    this.revision = p?.revision ?? 0
    this.imported = new Set(data.guest_import_ids)
    let photos = new Map<string, string>()
    this.photoWarning = ''
    try { photos = this.readPhotos() }
    catch { this.photoWarning = 'Photos saved on this device could not be read.' }
    this.baseline = {
      ...initial,
      settings: p ? { displayName: p.display_name, warningDays: p.warning_days, inventoryView: p.inventory_view }
        : { ...initial.settings, displayName: this.displayName },
      inventory: data.inventory.map((row) => inventoryItem(row, photos.get(row.id))),
      shopping: data.shopping.map(shoppingItem),
      activity: data.activity.map((row) => ({ ...row, at: new Date(row.at).toISOString() })),
    }
    return this.baseline
  }

  private async apply(changes: WorkspaceChanges) {
    const { data, error, status } = await this.client.rpc('kostmate_apply', {
      p_owner: this.owner, p_expected_revision: this.revision, p_changes: changes,
    })
    if (error?.code === 'PT409' || error?.code === '40001' || status === 409) throw new WorkspaceConflict()
    if (error || !data) throw new Error('The cloud change could not be confirmed. Refresh your workspace before retrying.')
    this.revision = data.revision
    return data
  }

  async save(next: AppState) {
    const old = this.baseline
    if (!old) throw new Error('Refresh the cloud workspace before making changes.')
    const inventory = diff(old.inventory.map(inventoryRow), next.inventory.map(inventoryRow))
    const shopping = diff(old.shopping.map(shoppingRow), next.shopping.map(shoppingRow))
    const activityRow = (row: AppState['activity'][number]): ActivityRow => ({ ...row, demo: row.demo === true })
    const activity = diff(old.activity.map(activityRow), next.activity.map(activityRow))
    const settings = profile(next.settings)
    const changes: WorkspaceChanges = {}
    if (inventory.upsert.length) changes.inventory_upsert = inventory.upsert
    if (inventory.remove.length) changes.inventory_delete = inventory.remove
    if (shopping.upsert.length) changes.shopping_upsert = shopping.upsert
    if (shopping.remove.length) changes.shopping_delete = shopping.remove
    if (activity.upsert.length) changes.activity_upsert = activity.upsert
    if (activity.remove.length) changes.activity_delete = activity.remove
    if (JSON.stringify(settings) !== JSON.stringify(profile(old.settings))) changes.settings = settings
    if (Object.keys(changes).length) await this.apply(changes)

    const before = new Map(old.inventory.map(({ id, image }) => [id, image]))
    const images = new Map(next.inventory.map(({ id, image }) => [id, image]))
    const changedPhotos = [...new Set([...before.keys(), ...images.keys()])]
      .filter((id) => before.get(id) !== images.get(id))
    if (changedPhotos.length) {
      this.photoWarning = ''
      try {
        const photos = this.readPhotos()
        for (const id of changedPhotos) {
          const image = images.get(id)
          if (image) photos.set(id, image)
          else photos.delete(id)
        }
        this.storage.setItem(this.photoKey, JSON.stringify([...photos]))
      } catch {
        this.photoWarning = 'Item details were saved. The photo change could not be saved on this device.'
      }
    }
    this.baseline = next
  }

  importable(items: Item[]) {
    const existing = new Set(this.baseline?.inventory.map((item) => item.id))
    return items.filter((item) => !item.demo && !item.id.startsWith('sample-')
      && !this.imported.has(item.id) && !existing.has(item.id))
  }

  async import(items: Item[]) {
    const rows = this.importable(items).map(inventoryRow)
    if (!rows.length) return 0
    const result = await this.apply({ import_inventory: rows })
    for (const row of rows) this.imported.add(row.id)
    return result.imported
  }
}
