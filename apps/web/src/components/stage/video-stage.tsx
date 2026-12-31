import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { isAbort } from '@/modules/detector/client'
import { errorMessage } from '@/lib/format'
import { useLatest } from '@/lib/use-latest'
import { confidenceFloor, useRefine, type StageProps } from './shared'
import { StageBox } from './stage-box'
import { VideoControls, type PlaybackState } from './video-controls'

interface Props extends StageProps {
  url: string
  name: string
  onSize: (size: { width: number; height: number }) => void
  onDrop: (count: number) => void
  children?: ReactNode
}

const frameCallbacks = typeof HTMLVideoElement !== 'undefined' && 'requestVideoFrameCallback' in HTMLVideoElement.prototype

const initial: PlaybackState = { playing: false, time: 0, duration: 0, rate: 1, loop: true, frame: 1 / 30 }

/**
 * Plays a video and detects on its frames in the worker, one frame in flight.
 * While a detection runs, the newest presented frame waits; older ones are dropped and counted.
 */
export function VideoStage(props: Props) {
  const { client, model, url, name, thresholds, children } = props
  const video = useRef<HTMLVideoElement>(null)
  const latest = useLatest(props)
  const [playback, setPlayback] = useState(initial)
  const [ready, setReady] = useState(false)
  const [kept, setKept] = useState(false)
  const keptRef = useRef(false)
  /** The session signal of the detection in flight, if any. */
  const busy = useRef<AbortSignal>(undefined)
  const wantStill = useRef(false)
  const waiting = useRef(false)
  const session = useRef<AbortController>(undefined)
  const resume = useRef(false)

  const update = useCallback(
    (changes: Partial<PlaybackState>) => setPlayback((current) => ((Object.keys(changes) as (keyof PlaybackState)[]).every((key) => current[key] === changes[key]) ? current : { ...current, ...changes })),
    [],
  )

  const detect = useCallback(
    async (still: boolean) => {
      const { client, model, thresholds, onDrop, onResult, onError } = latest.current
      const element = video.current
      const signal = session.current?.signal
      if (!client || !model || !element || !signal || signal.aborted || element.readyState < 2 || !element.videoWidth) return
      if (busy.current && !busy.current.aborted) {
        if (still) wantStill.current = true
        else {
          // Keep only the newest frame waiting; the one it replaces is dropped.
          if (waiting.current) onDrop(1)
          waiting.current = true
        }
        return
      }
      busy.current = signal
      try {
        const bitmap = await createImageBitmap(element)
        const result = await client.call('analyze', { image: bitmap, options: thresholds, floor: still ? confidenceFloor : undefined }, { signal, transfer: [bitmap] })
        if (signal.aborted) return
        keptRef.current = still
        setKept(still)
        onResult(result, still ? 'still' : 'frame')
      } catch (error) {
        if (!signal.aborted && !isAbort(error)) onError(`Could not analyze this frame. ${errorMessage(error)}`)
      } finally {
        if (busy.current === signal) busy.current = undefined
        if (!signal.aborted && wantStill.current) {
          wantStill.current = false
          waiting.current = false
          void detect(true)
        } else if (!signal.aborted && waiting.current) {
          // Start on the newest frame right away instead of waiting for the next one.
          waiting.current = false
          if (video.current && !video.current.paused) void detect(false)
        }
      }
    },
    [latest],
  )

  // One detection session per model; stale results are discarded.
  useEffect(() => {
    if (!client || !model) return
    const controller = new AbortController()
    session.current = controller
    keptRef.current = false
    setKept(false)
    wantStill.current = false
    waiting.current = false
    if (video.current?.paused) void detect(true)
    return () => controller.abort()
  }, [client, model, detect])

  useEffect(() => {
    const element = video.current
    if (!playback.playing || !model || !element) return
    if (frameCallbacks) {
      let handle = 0
      let presented: number | undefined
      let media: number | undefined
      let shown = 0
      let best = 0.2
      const onFrame: VideoFrameRequestCallback = (now, metadata) => {
        // Frames the page never saw count as dropped too.
        if (presented !== undefined && metadata.presentedFrames - presented > 1) latest.current.onDrop(metadata.presentedFrames - presented - 1)
        // The shortest step between presented frames estimates the frame duration.
        if (media !== undefined && metadata.mediaTime > media && metadata.mediaTime - media < best) {
          best = metadata.mediaTime - media
          update({ frame: best })
        }
        presented = metadata.presentedFrames
        media = metadata.mediaTime
        if (now - shown > 100) {
          shown = now
          update({ time: metadata.mediaTime })
        }
        void detect(false)
        handle = element.requestVideoFrameCallback(onFrame)
      }
      handle = element.requestVideoFrameCallback(onFrame)
      return () => element.cancelVideoFrameCallback(handle)
    }
    let handle = 0
    let last = -1
    const tick = () => {
      if (element.currentTime !== last) {
        last = element.currentTime
        update({ time: last })
        void detect(false)
      }
      handle = requestAnimationFrame(tick)
    }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playback.playing, model, detect, update, latest])

  // While paused, a threshold change refines the kept analysis or detects the shown frame again.
  useEffect(() => {
    if (ready && !playback.playing && !keptRef.current) void detect(true)
  }, [thresholds, ready, playback.playing, detect])

  useRefine(props, kept && !playback.playing)

  // Pause in background tabs, where frames stop anyway, and resume on return.
  useEffect(() => {
    const onVisibility = () => {
      const element = video.current
      if (!element) return
      if (document.hidden && !element.paused) {
        resume.current = true
        element.pause()
      } else if (!document.hidden && resume.current) {
        resume.current = false
        void element.play().catch(() => {})
      }
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => document.removeEventListener('visibilitychange', onVisibility)
  }, [])

  // Release the decoder when the source goes away.
  useEffect(
    () => () => {
      const element = video.current
      if (!element) return
      element.pause()
      element.removeAttribute('src')
      element.load()
    },
    [],
  )

  return (
    <>
      <StageBox>
        <video
          ref={video}
          src={url}
          aria-label={name}
          muted
          playsInline
          preload="auto"
          loop={playback.loop}
          className="absolute inset-0 size-full object-contain"
          onLoadedData={(event) => {
            const element = event.currentTarget
            latest.current.onSize({ width: element.videoWidth, height: element.videoHeight })
            setReady(true)
            void detect(true)
          }}
          onDurationChange={(event) => update({ duration: event.currentTarget.duration })}
          onPlay={() => update({ playing: true })}
          onPause={(event) => {
            update({ playing: false, time: event.currentTarget.currentTime })
            void detect(true)
          }}
          onSeeked={(event) => {
            update({ time: event.currentTarget.currentTime })
            if (event.currentTarget.paused) void detect(true)
          }}
          onTimeUpdate={(event) => {
            if (event.currentTarget.paused) update({ time: event.currentTarget.currentTime })
          }}
          onRateChange={(event) => update({ rate: event.currentTarget.playbackRate })}
          onError={() => latest.current.onError(`Could not play ${name}. Choose a WebM or MP4 video this browser can decode, or an image.`)}
        />
        {children}
      </StageBox>
      <VideoControls video={video} state={playback} ready={ready} onLoopChange={(loop) => update({ loop })} />
    </>
  )
}
