import { parseManifest, type ModelManifest } from './manifest.js'
import type { Bytes, LoadProgress, ModelSource } from './types.js'

export type ReadAsset = (location: string | URL, signal?: AbortSignal, onProgress?: (progress: LoadProgress) => void) => Promise<Uint8Array>

/** Fetch with streamed progress. Rejects non-2xx responses with their status. */
export async function fetchAsset(location: string | URL, signal?: AbortSignal, onProgress?: (progress: LoadProgress) => void): Promise<Uint8Array> {
  const response = await fetch(location, { signal })
  if (!response.ok) throw new Error(`Cannot load YOLO asset ${location}: HTTP ${response.status}`)
  const url = String(location)
  const length = Number(response.headers.get('content-length'))
  // Content-Length counts encoded bytes; it is only a reliable total without compression.
  const total = Number.isSafeInteger(length) && length > 0 && !response.headers.get('content-encoding') ? length : undefined
  if (!onProgress || !response.body) return new Uint8Array(await response.arrayBuffer())
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  onProgress({ url, loaded, total })
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    loaded += value.byteLength
    onProgress({ url, loaded, total })
  }
  if (chunks.length === 1) return chunks[0]!
  const bytes = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    bytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  return bytes
}

async function sha256(bytes: Uint8Array) {
  if (!globalThis.crypto?.subtle) throw new Error('Model verification requires Web Crypto (a secure context such as HTTPS or localhost)')
  const view = bytes.buffer instanceof ArrayBuffer ? bytes : bytes.slice()
  const hash = await crypto.subtle.digest('SHA-256', view as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(hash), (x) => x.toString(16).padStart(2, '0')).join('')
}

const toBytes = (value: Bytes) => (value instanceof ArrayBuffer ? new Uint8Array(value) : value)
const isBytes = (value: unknown): value is Bytes => value instanceof Uint8Array || value instanceof ArrayBuffer

function sibling(base: string | URL, file: string): string | URL {
  if (base instanceof URL) return new URL(file, base)
  const path = base.split(/[?#]/, 1)[0]!
  return path.replace(/[^/\\]*$/, file)
}

export interface LoadedModel {
  manifest: ModelManifest
  graph: Uint8Array
}

/** Resolve a model source to a validated manifest and its SHA-256-verified ONNX graph. */
export async function loadModel(source: ModelSource, read: ReadAsset, signal?: AbortSignal, onProgress?: (progress: LoadProgress) => void): Promise<LoadedModel> {
  signal?.throwIfAborted()
  let manifestSource: ModelManifest | string | URL
  let graphSource: Bytes | string | URL | undefined
  if (typeof source === 'string' || source instanceof URL) {
    manifestSource = source
  } else if (source && typeof source === 'object' && 'manifest' in source) {
    manifestSource = source.manifest
    graphSource = source.graph
  } else {
    throw new TypeError('Expected a preset name, a manifest path or URL, or { manifest, graph }')
  }

  let manifest: ModelManifest
  let base: string | URL | undefined
  if (typeof manifestSource === 'string' || manifestSource instanceof URL) {
    if (typeof manifestSource === 'string' && /^[\w-]+$/.test(manifestSource)) manifestSource = `models/${manifestSource}.json`
    const path = manifestSource instanceof URL ? manifestSource.pathname : manifestSource.split(/[?#]/, 1)[0]!
    if (!path.endsWith('.json')) throw new Error(`Expected a preset name or a .json model manifest, got ${String(manifestSource)}`)
    base = manifestSource
    manifest = parseManifest(JSON.parse(new TextDecoder().decode(await read(manifestSource, signal))))
  } else {
    manifest = parseManifest(manifestSource)
  }
  signal?.throwIfAborted()

  let graph: Uint8Array
  if (isBytes(graphSource)) graph = toBytes(graphSource)
  else {
    const location = graphSource ?? (base ? sibling(base, manifest.file) : undefined)
    if (!location) throw new Error('A manifest object needs graph bytes or a graph location')
    graph = await read(location, signal, onProgress)
  }
  signal?.throwIfAborted()
  if (graph.byteLength !== manifest.bytes) throw new Error(`Expected ${manifest.file} to have ${manifest.bytes} bytes, got ${graph.byteLength}`)
  const actual = await sha256(graph)
  if (actual !== manifest.sha256) throw new Error(`SHA-256 mismatch for ${manifest.file}: expected ${manifest.sha256}, got ${actual}`)
  return { manifest, graph }
}
