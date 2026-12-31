import { defineConfig, devices } from '@playwright/test'

// Without a GPU, Chromium exposes WebGPU through SwiftShader only with this flag.
// The detector's 'auto' mode skips software adapters; tests force 'webgpu' to cover it.
const chromiumArgs = ['--enable-unsafe-webgpu', '--enable-precise-memory-info', '--js-flags=--expose-gc']
// Override to run suites side by side, e.g. PORT=4174 OUT_DIR=dist-api after building there.
const port = Number(process.env.PORT ?? 4173)
const outDir = process.env.OUT_DIR ?? 'dist-test'

export default defineConfig({
  testDir: 'tests/browser',
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 60_000 },
  reporter: [['list']],
  use: { baseURL: `http://127.0.0.1:${port}` },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'], launchOptions: { executablePath: process.env.CHROMIUM, args: chromiumArgs } } },
    { name: 'firefox', use: { ...devices['Desktop Firefox'], launchOptions: { executablePath: process.env.FIREFOX } } },
    { name: 'webkit', use: { ...devices['Desktop Safari'], launchOptions: { executablePath: process.env.WEBKIT } } },
  ],
  webServer: {
    command: `pnpm --filter @yolo/example preview --outDir ${outDir} --host 127.0.0.1 --port ${port} --strictPort --bypass-lock`,
    url: `http://127.0.0.1:${port}/api-test.html`,
    reuseExistingServer: false,
  },
})
