import type { Category } from '../inventory'
export type ScannerSample = { id: string; label: string; path: string; category: Category | 'mixed' }

// The Phase 5 kitchen illustration is the existing sample. Add approved
// standalone pantry, skincare, and daily-use photos here as they become available.
export const scannerSamples: readonly ScannerSample[] = [
  { id: 'kitchen', label: 'Kitchen shelf (mixed sample)', path: 'images/kitchen.webp', category: 'mixed' },
]

export function sampleUrl(sample: ScannerSample) {
  return new URL(sample.path, new URL(import.meta.env.BASE_URL, window.location.origin))
}
