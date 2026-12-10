import { emptyState, type AppState } from './inventory'

export interface InventoryRepository {
  load(): Promise<AppState>
  save(state: AppState): Promise<void>
}

export class LocalInventoryRepository implements InventoryRepository {
  constructor(private readonly storage: Pick<Storage, 'getItem' | 'setItem'>, private readonly key = 'kostmate:v1') {}

  async load(): Promise<AppState> {
    const raw = this.storage.getItem(this.key)
    if (!raw) return emptyState()
    const data = JSON.parse(raw) as Partial<AppState> | null
    if (!data || data.version !== 1 || !Array.isArray(data.inventory) || !Array.isArray(data.shopping)
        || !Array.isArray(data.activity) || !data.settings || typeof data.settings.displayName !== 'string'
        || !Number.isInteger(data.settings.warningDays) || !['grid', 'list'].includes(data.settings.inventoryView)) {
      throw new Error('This saved inventory could not be read.')
    }
    return data as AppState
  }

  async save(state: AppState) {
    this.storage.setItem(this.key, JSON.stringify(state))
  }
}
