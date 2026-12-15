import { verifyMetadata, type ModelMetadata } from '../onnx/contract'

export const v1 = 'v1_baseline'
export const v2Models = ['v2n_finetuned', 'v2s_comparison'] as const
export const modelIds = [v1, ...v2Models] as const
export type ModelId = typeof modelIds[number]
export const modelNames: Record<ModelId, string> = {
  v1_baseline: 'V1 Nano', v2n_finetuned: 'V2 Nano', v2s_comparison: 'V2 Small',
}
const baselineSha = '82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff'
export const benchmarkSha = 'f19a2394aaa257d7f367ddcf0bd9cf8e25cf1c30c10bc2b21f78950cb42ca82e'
export type LabModel = { id: ModelId; local?: { file: File; metadata: ModelMetadata; checkpointSha256: string } }

export async function sha256(bytes: ArrayBuffer) {
  const hash = await crypto.subtle.digest('SHA-256', bytes)
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('')
}

export async function loadModel(model: LabModel) {
  const root = new URL(import.meta.env.BASE_URL, self.location.origin)
  const options = { mode: 'same-origin', redirect: 'error' } as const
  let metadata: ModelMetadata
  let bytes: ArrayBuffer
  if (model.id === v1) {
    const info = await fetch(new URL('models/kostmate-yolo26n.metadata.json', root), options)
    if (!info.ok) throw new Error('V1 metadata could not load.')
    metadata = verifyMetadata(await info.json())
    if (metadata.sha256 !== baselineSha) throw new Error('V1 metadata does not match the pinned production hash.')
    const response = await fetch(new URL('models/kostmate-yolo26n.onnx', root), options)
    if (!response.ok) throw new Error('V1 model file could not load.')
    bytes = await response.arrayBuffer()
  } else {
    if (!model.local) throw new Error('Select the verified local ONNX package for this model.')
    metadata = model.local.metadata
    if (model.local.file.size !== metadata.size_bytes) throw new Error('ONNX file size differs from the verification receipt.')
    bytes = await model.local.file.arrayBuffer()
  }
  if (bytes.byteLength !== metadata.size_bytes || await sha256(bytes) !== metadata.sha256) {
    throw new Error('ONNX file SHA-256 or size differs from the verification receipt.')
  }
  return { bytes, metadata }
}

const hashPattern = /^[a-f0-9]{64}$/

export async function readLocalModels(files: FileList) {
  const items = Array.from(files)
  const receipt = items.find(file => file.name === 'model-lab-receipt.json')
  if (!receipt || receipt.size > 65536) throw new Error('Select model-lab-receipt.json and the verified ONNX files.')
  const data = JSON.parse(await receipt.text())
  if (data.schema !== 1 || data.benchmark_sha256 !== benchmarkSha || !hashPattern.test(data.selection_sha256)
    || data.selected_v2 !== 'v2s_comparison' || !data.models) {
    throw new Error('The receipt must identify the frozen KostMate V2 benchmark and selection.')
  }
  const loaded: Partial<Record<ModelId, LabModel>> = {}
  for (const id of v2Models) {
    const file = items.find(item => item.name === id + '.onnx')
    if (!file) continue
    const metadata = verifyMetadata(data.models[id])
    const checkpointSha256 = data.models[id].checkpoint_sha256
    if (!hashPattern.test(checkpointSha256) || metadata.sha256 === baselineSha || file.size !== metadata.size_bytes
      || metadata.size_bytes > 128 * 1024 * 1024) {
      throw new Error('The receipt and model file disagree for ' + modelNames[id] + '.')
    }
    loaded[id] = { id, local: { file, metadata, checkpointSha256 } }
  }
  if (!Object.keys(loaded).length) throw new Error('Select at least one V2 ONNX alongside the verification receipt.')
  return loaded
}
