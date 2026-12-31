import { useCallback, useEffect, useState } from 'react'
import { catalog, probe, type Availability, type ModelName } from './catalog'
import { DetectorClient, isAbort } from './client'
import type { BackendChoice, LoadedModel, LoadPhase, WorkerInfo } from './protocol'

export type ModelState =
  | { status: 'loading'; name: ModelName; phase: LoadPhase; loaded: number; total?: number }
  | { status: 'ready'; name: ModelName; model: LoadedModel }
  | { status: 'error'; name: ModelName; error: string }

/** One detector worker for the page, terminated on unmount and when the page unloads. */
export function useDetectorClient() {
  const [client, setClient] = useState<DetectorClient>()
  const [info, setInfo] = useState<WorkerInfo>()

  useEffect(() => {
    const created = new DetectorClient()
    setClient(created)
    created.call('info').then(setInfo, () => {})
    const terminate = () => created.terminate()
    window.addEventListener('pagehide', terminate)
    return () => {
      window.removeEventListener('pagehide', terminate)
      created.terminate()
    }
  }, [])

  return { client, info }
}

/** Load `name` on `backend`, aborting and releasing the previous model first. */
export function useModel(client: DetectorClient | undefined, name: ModelName, backend: BackendChoice) {
  const [state, setState] = useState<ModelState>({ status: 'loading', name, phase: 'download', loaded: 0 })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!client) return
    const controller = new AbortController()
    const { signal } = controller
    setState({ status: 'loading', name, phase: 'download', loaded: 0 })
    const url = catalog.find((model) => model.name === name)!.url
    client
      .call(
        'load',
        { url, backend },
        {
          signal,
          onProgress: ({ phase, loaded, total }) => {
            if (!signal.aborted) setState({ status: 'loading', name, phase, loaded, total })
          },
        },
      )
      .then(
        (model) => {
          if (!signal.aborted) setState({ status: 'ready', name, model })
        },
        (error: unknown) => {
          if (signal.aborted || isAbort(error)) return
          setState({ status: 'error', name, error: error instanceof Error ? error.message : String(error) })
        },
      )
    return () => controller.abort()
  }, [client, name, backend, attempt])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])
  return { state, retry }
}

/** Which model manifests the server has. */
export function useAvailability() {
  const [availability, setAvailability] = useState<Partial<Record<ModelName, Availability>>>({})

  useEffect(() => {
    const controller = new AbortController()
    for (const { name } of catalog) {
      probe(name, controller.signal).then(
        (status) => setAvailability((current) => ({ ...current, [name]: status })),
        () => {},
      )
    }
    return () => controller.abort()
  }, [])

  return availability
}
