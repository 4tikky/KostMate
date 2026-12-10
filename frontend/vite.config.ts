import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({ plugins: [react(), tailwindcss()], worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web/wasm', 'onnxruntime-web/webgpu'] } })
