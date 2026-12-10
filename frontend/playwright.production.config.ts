import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './production-tests',
  use: {
    baseURL: 'http://127.0.0.1:4175',
    launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH },
  },
  webServer: {
    command: 'npm run build && npm run preview -- --host 127.0.0.1 --port 4175 --strictPort',
    url: 'http://127.0.0.1:4175',
    env: {
      VITE_SUPABASE_URL: 'http://127.0.0.1:54399',
      VITE_SUPABASE_PUBLISHABLE_KEY: 'sb_publishable_kostmate_fixture',
      VITE_SUPABASE_ANON_KEY: '',
      VITE_KOSTMATE_WEBGPU: '',
    },
  },
})
