import { existsSync, readdirSync, symlinkSync } from 'node:fs'
import { resolve } from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Connect, type Plugin } from 'vite'

// Cross-origin isolation enables SharedArrayBuffer, which ONNX Runtime needs for WASM threads.
const headers = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }
const publicDir = resolve(import.meta.dirname, '../../.cache/example')

// Vite answers revalidation with a bare 304 that lacks these headers, and WebKit
// then refuses to start a worker from the cached script. Always send full responses.
function isolateEveryResponse(): Plugin {
  const strip: Connect.NextHandleFunction = (request, _response, next) => {
    delete request.headers['if-none-match']
    delete request.headers['if-modified-since']
    next()
  }
  return {
    name: 'isolate-every-response',
    configureServer: (server) => void server.middlewares.use(strip),
    configurePreviewServer: (server) => void server.middlewares.use(strip),
  }
}

// Test builds link the local models and media (up to 1.6 GB) instead of copying them.
function linkPublicDir(outDir: string): Plugin {
  return {
    name: 'link-public-dir',
    apply: 'build',
    closeBundle() {
      if (!existsSync(publicDir)) return
      for (const entry of readdirSync(publicDir)) {
        const target = resolve(import.meta.dirname, outDir, entry)
        if (!existsSync(target)) symlinkSync(resolve(publicDir, entry), target)
      }
    },
  }
}

export default defineConfig(({ mode }) => {
  const test = mode === 'test'
  const outDir = process.env.OUT_DIR ?? 'dist-test'
  return {
    plugins: [react(), tailwindcss(), isolateEveryResponse(), ...(test ? [linkPublicDir(outDir)] : [])],
    build: test ? { outDir, copyPublicDir: false, rolldownOptions: { input: ['index.html', 'api-test.html'] } } : {},
    publicDir,
    resolve: { alias: { '@': resolve(import.meta.dirname, 'src') } },
    server: { headers },
    preview: { headers },
    worker: { format: 'es' },
    // Keep the WASM asset relative to ONNX Runtime's import.meta.url in dev.
    optimizeDeps: { exclude: ['onnxruntime-web'] },
  }
})
