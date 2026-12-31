import { useEffect } from 'react'
import type { DetectorClient } from '@/modules/detector/client'
import { isAbort } from '@/modules/detector/client'
import type { FrameResult, LoadedModel, Thresholds } from '@/modules/detector/protocol'
import { errorMessage } from '@/lib/format'
import { useLatest } from '@/lib/use-latest'

/** Stills are inferred once at this confidence; sliders above it refine without inference. */
export const confidenceFloor = 0.05

/** 'still' keeps the analysis for refinement, 'frame' is a one-off video frame, 'refine' reuses the kept analysis. */
export type ResultKind = 'still' | 'frame' | 'refine'

export interface StageProps {
  client?: DetectorClient
  model?: LoadedModel
  thresholds: Thresholds
  onResult: (result: FrameResult, kind: ResultKind) => void
  onError: (message: string) => void
}

/** Answer threshold changes from the analysis kept in the worker, without inference. */
export function useRefine({ client, thresholds, onResult, onError }: StageProps, enabled: boolean) {
  const callbacks = useLatest({ onResult, onError })
  useEffect(() => {
    if (!enabled || !client) return
    const controller = new AbortController()
    const { signal } = controller
    client.call('select', { options: thresholds }, { signal }).then(
      (result) => {
        if (!signal.aborted) callbacks.current.onResult(result, 'refine')
      },
      (error: unknown) => {
        if (!signal.aborted && !isAbort(error)) callbacks.current.onError(`Could not apply the thresholds. ${errorMessage(error)}`)
      },
    )
    return () => controller.abort()
  }, [client, enabled, thresholds, callbacks])
}
