import type { Transform } from './contract'

export const canvasSize = 640
const plane = canvasSize * canvasSize
const weightScale = 2048
const padding = 114 / 255
function roundEven(value: number) {
  const integer = Math.floor(value)
  return value - integer === .5 ? integer + (integer % 2) : Math.round(value)
}

export function letterboxTransform(width: number, height: number): Transform {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1) {
    throw new Error('The image has invalid dimensions.')
  }
  const scale = Math.min(canvasSize / height, canvasSize / width)
  const resizedWidth = Math.max(1, roundEven(width * scale))
  const resizedHeight = Math.max(1, roundEven(height * scale))
  return {
    width, height, scale, resizedWidth, resizedHeight,
    left: Math.floor((canvasSize - resizedWidth) / 2),
    top: Math.floor((canvasSize - resizedHeight) / 2),
  }
}

function axis(input: number, output: number) {
  return Array.from({ length: output }, (_, i) => {
    const coordinate = (i + .5) * input / output - .5
    const a = Math.max(0, Math.min(input - 1, Math.floor(coordinate)))
    const b = Math.max(0, Math.min(input - 1, Math.floor(coordinate) + 1))
    return { a, b, weight: roundEven((coordinate - Math.floor(coordinate)) * weightScale) }
  })
}

export function letterboxRgb(rgba: Uint8ClampedArray, width: number, height: number) {
  const transform = letterboxTransform(width, height)
  if (rgba.length !== width * height * 4) throw new Error('The decoded image is incomplete.')
  const { resizedWidth, resizedHeight, left, top } = transform
  const data = new Float32Array(3 * plane).fill(padding)
  const xs = axis(width, resizedWidth)
  const ys = axis(height, resizedHeight)
  for (let y = 0; y < resizedHeight; y++) {
    const vy = ys[y]
    for (let x = 0; x < resizedWidth; x++) {
      const vx = xs[x]
      const at = (y + top) * canvasSize + x + left
      const aa = (vy.a * width + vx.a) * 4
      const ab = (vy.a * width + vx.b) * 4
      const ba = (vy.b * width + vx.a) * 4
      const bb = (vy.b * width + vx.b) * 4
      for (let channel = 0; channel < 3; channel++) {
        const upper = rgba[aa + channel] * (weightScale - vx.weight) + rgba[ab + channel] * vx.weight
        const lower = rgba[ba + channel] * (weightScale - vx.weight) + rgba[bb + channel] * vx.weight
        // Match OpenCV's fixed-point uint8 INTER_LINEAR vertical accumulation.
        const value = ((((weightScale - vy.weight) * (upper >> 4)) >> 16)
          + ((vy.weight * (lower >> 4)) >> 16) + 2) >> 2
        data[channel * plane + at] = value / 255
      }
    }
  }
  return { data, transform }
}

export async function decodePhoto(blob: Blob) {
  let bitmap: ImageBitmap
  try { bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', colorSpaceConversion: 'none' }) }
  catch { throw new Error('This image could not be decoded. Try a JPG, PNG or WebP file.') }
  try {
    const { width, height } = bitmap
    if (width * height > 40_000_000) throw new Error('Choose an image under 40 megapixels.')
    const canvas = new OffscreenCanvas(width, height)
    const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true })
    if (!ctx) throw new Error('Image decoding is unavailable in this browser.')
    ctx.fillStyle = 'rgb(114, 114, 114)'
    ctx.fillRect(0, 0, width, height)
    ctx.drawImage(bitmap, 0, 0)
    return letterboxRgb(ctx.getImageData(0, 0, width, height).data, width, height)
  } finally { bitmap.close() }
}
