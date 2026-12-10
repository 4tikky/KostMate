import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'e2e',
  use: { launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH } },
  projects: [
    { name: 'guest', testIgnore: 'account.spec.ts', use: { baseURL: 'http://127.0.0.1:4173' } },
    { name: 'account', testMatch: 'account.spec.ts', use: { baseURL: 'http://127.0.0.1:4174' } },
  ],
  webServer: [
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 4173 --strictPort',
      url: 'http://127.0.0.1:4173',
      env: { VITE_SUPABASE_URL: '', VITE_SUPABASE_PUBLISHABLE_KEY: '', VITE_SUPABASE_ANON_KEY: '' },
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 4174 --strictPort',
      url: 'http://127.0.0.1:4174',
      env: { VITE_SUPABASE_URL: 'http://127.0.0.1:54399', VITE_SUPABASE_PUBLISHABLE_KEY: 'sb_publishable_kostmate_fixture' },
    },
  ],
})
