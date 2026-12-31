import type { Calls, LoadProgressEvent, Method, Request, Response } from './protocol'

interface Pending {
  resolve: (value: never) => void
  reject: (reason: unknown) => void
  onProgress?: (progress: LoadProgressEvent) => void
  cleanup: () => void
}

export interface CallOptions {
  signal?: AbortSignal
  transfer?: Transferable[]
  onProgress?: (progress: LoadProgressEvent) => void
}

export const isAbort = (error: unknown) => error instanceof DOMException && error.name === 'AbortError'

/** A typed, promise-based connection to the detector worker. Each call has a request id. */
export class DetectorClient {
  #worker: Worker
  #next = 1
  #pending = new Map<number, Pending>()
  #closed = false

  constructor() {
    this.#worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: 'yolo-detector' })
    this.#worker.addEventListener('message', ({ data }: MessageEvent<Response>) => this.#receive(data))
    this.#worker.addEventListener('error', (event) => {
      event.preventDefault()
      this.#failAll(new Error(event.message || 'The detector worker failed to start'))
    })
  }

  call<M extends Method>(
    method: M,
    ...[params, options = {}]: Calls[M]['params'] extends undefined ? [params?: undefined, options?: CallOptions] : [params: Calls[M]['params'], options?: CallOptions]
  ): Promise<Calls[M]['result']> {
    const { signal, transfer = [], onProgress } = options
    if (this.#closed) return Promise.reject(new Error('The detector worker was terminated'))
    if (signal?.aborted) {
      for (const item of transfer) if (item instanceof ImageBitmap) item.close()
      return Promise.reject(new DOMException('The operation was aborted', 'AbortError'))
    }
    const id = this.#next++
    return new Promise<Calls[M]['result']>((resolve, reject) => {
      const abort = () => {
        this.#worker.postMessage({ id, method: 'abort' } satisfies Request)
        this.#settle(id)?.reject(new DOMException('The operation was aborted', 'AbortError'))
      }
      signal?.addEventListener('abort', abort, { once: true })
      this.#pending.set(id, { resolve: resolve as (value: never) => void, reject, onProgress, cleanup: () => signal?.removeEventListener('abort', abort) })
      this.#worker.postMessage({ id, method, params } as Request, transfer)
    })
  }

  /** Stop the worker, releasing every session and buffer it holds. */
  terminate() {
    if (this.#closed) return
    this.#closed = true
    this.#worker.terminate()
    this.#failAll(new DOMException('The detector worker was terminated', 'AbortError'))
  }

  #settle(id: number) {
    const pending = this.#pending.get(id)
    if (!pending) return undefined
    this.#pending.delete(id)
    pending.cleanup()
    return pending
  }

  #receive(message: Response) {
    if (message.type === 'progress') {
      this.#pending.get(message.id)?.onProgress?.(message.progress)
      return
    }
    const pending = this.#settle(message.id)
    if (!pending) return
    if (message.type === 'result') pending.resolve(message.result as never)
    else pending.reject(message.name === 'AbortError' ? new DOMException(message.error, 'AbortError') : new Error(message.error))
  }

  #failAll(error: Error) {
    for (const id of this.#pending.keys()) this.#settle(id)?.reject(error)
  }
}
