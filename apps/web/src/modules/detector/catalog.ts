import { models, type ModelName } from '@hiddentn/yolo.js/browser'

export type { ModelName }

export interface CatalogEntry {
  name: ModelName
  title: string
  family: string
  dataset: string
  classes: number
  input: number
  /** Approximate download size; the manifest has the exact graph size. */
  bytes: number
  tree: boolean
  url: string
}

/** Models at or above this size ask for confirmation before downloading. */
export const largeModelBytes = 150_000_000

export const defaultModel: ModelName = 'yolov3-tiny'

export const catalog: readonly CatalogEntry[] = (Object.keys(models) as ModelName[]).map((name) => {
  const { title, family, dataset, classes, input, graphBytes, head } = models[name]
  return { name, title, family, dataset, classes, input, bytes: graphBytes, tree: head === 'tree', url: modelUrl(name) }
})

export function modelUrl(name: ModelName) {
  return new URL(`${import.meta.env.BASE_URL}models/${name}.json`, location.origin).href
}

export function entry(name: ModelName): CatalogEntry {
  return catalog.find((model) => model.name === name)!
}

export const isLarge = (model: CatalogEntry) => model.bytes >= largeModelBytes

export type Availability = 'checking' | 'available' | 'missing'

/** Whether a model's manifest is served. Missing models come from `pnpm model:prepare <name>`. */
export async function probe(name: ModelName, signal?: AbortSignal): Promise<Availability> {
  try {
    // Ask for JSON so a dev server's HTML fallback doesn't count as a manifest.
    const response = await fetch(modelUrl(name), { method: 'HEAD', headers: { accept: 'application/json' }, signal })
    const type = response.headers.get('content-type') ?? ''
    return response.ok && !type.includes('text/html') ? 'available' : 'missing'
  } catch (error) {
    if (signal?.aborted) throw error
    return 'missing'
  }
}
