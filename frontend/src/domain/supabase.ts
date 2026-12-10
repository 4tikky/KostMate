import { createClient } from '@supabase/supabase-js'
import type { Activity, Item, Settings, ShoppingItem } from './inventory'

export type InventoryRow = Pick<Item, 'id' | 'name' | 'category' | 'quantity' | 'unit' | 'notes'> & {
  detected_class: Item['detectedClass'] | null
  detection_origin: Item['detectionOrigin'] | null
  original_detected_class: Item['originalDetectedClass'] | null
  model_confidence: number | null
  brand: string | null
  purchased_on: string
  expiry_kind: Item['expiryKind']
  expires_on: string | null
  opened_on: string | null
  pao_months: number | null
  low_stock_at: number | null
  created_at: string
  updated_at: string
  demo: boolean
}
export type ShoppingRow = Omit<ShoppingItem, 'sourceItemId' | 'demo'> & { source_item_id: string | null; demo: boolean }
export type ActivityRow = Omit<Activity, 'demo'> & { demo: boolean }
export type Profile = { display_name: string; warning_days: number; inventory_view: Settings['inventoryView'] }
type Snapshot = {
  profile: (Profile & { revision: number }) | null
  inventory: InventoryRow[]
  shopping: ShoppingRow[]
  activity: ActivityRow[]
  guest_import_ids: string[]
}
export type WorkspaceChanges = {
  settings?: Profile
  inventory_upsert?: InventoryRow[]
  inventory_delete?: string[]
  shopping_upsert?: ShoppingRow[]
  shopping_delete?: string[]
  activity_upsert?: ActivityRow[]
  activity_delete?: string[]
  import_inventory?: InventoryRow[]
}
type Database = { public: {
  Tables: Record<never, never>
  Views: Record<never, never>
  Functions: {
    kostmate_workspace: { Args: { p_owner: string }; Returns: Snapshot }
    kostmate_apply: {
      Args: { p_owner: string; p_expected_revision: number; p_changes: WorkspaceChanges }
      Returns: { revision: number; imported: number }
    }
  }
} }

export function publicKey(key: string) {
  if (key.startsWith('sb_publishable_')) return true
  try {
    const body = key.split('.')[1]?.replace(/-/g, '+').replace(/_/g, '/')
    return Boolean(body && JSON.parse(atob(body)).role === 'anon')
  } catch {
    return false
  }
}

const url = import.meta.env.VITE_SUPABASE_URL?.trim()
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY?.trim() || import.meta.env.VITE_SUPABASE_ANON_KEY?.trim()

function configure() {
  if (!url && !key) return { error: '' }
  try {
    const address = new URL(url ?? '')
    const validUrl = address.protocol === 'https:'
      || (address.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(address.hostname))
    if (!validUrl || address.username || address.password || address.search || address.hash || !key || !publicKey(key)) {
      throw new Error()
    }
    return { client: createClient<Database>(address.href, key, { auth: { flowType: 'implicit' } }), error: '' }
  } catch {
    return { error: 'Account sync needs a valid Supabase URL and a publishable or legacy anon key.' }
  }
}

export const supabase = configure()
export type SupabaseClient = NonNullable<typeof supabase.client>
