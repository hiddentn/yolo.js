import { ArrowUpRight, CircleAlert, Film, Image as ImageIcon, LoaderCircle, RotateCw, Scan, Upload, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { DetectionList } from '@/components/detection-list'
import { DetectionOverlay } from '@/components/detection-overlay'
import { LargeModelDialog } from '@/components/large-model-dialog'
import { MetricsPanel } from '@/components/metrics-panel'
import { loadingLabel, ModelPanel } from '@/components/model-panel'
import { defaultSettings, SettingsPanel, type Settings } from '@/components/settings-panel'
import { SourcePicker } from '@/components/source-picker'
import { ImageStage } from '@/components/stage/image-stage'
import type { ResultKind } from '@/components/stage/shared'
import { VideoStage } from '@/components/stage/video-stage'
import { Alert, AlertAction, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { defaultModel, entry, isLarge, type ModelName } from '@/modules/detector/catalog'
import type { BackendChoice, FrameResult, Thresholds } from '@/modules/detector/protocol'
import { useAvailability, useDetectorClient, useModel } from '@/modules/detector/use-detector'
import { RollingMetrics, type MetricsSnapshot } from '@/lib/metrics'
import { defaultSource, fromFile, parseCredit, type Credit, type Source } from '@/lib/sources'
import { cn } from '@/lib/utils'

function useCredits() {
  const [credits, setCredits] = useState<Record<string, Credit>>({})
  useEffect(() => {
    const controller = new AbortController()
    fetch(`${import.meta.env.BASE_URL}videos/credits.json`, { signal: controller.signal })
      .then((response) => (response.ok ? (response.json() as Promise<Record<string, string>>) : {}))
      .then((data: Record<string, string>) => setCredits(Object.fromEntries(Object.entries(data).map(([key, value]) => [key, parseCredit(String(value))]))))
      .catch(() => {})
    return () => controller.abort()
  }, [])
  return credits
}

export function App() {
  const { client, info } = useDetectorClient()
  const availability = useAvailability()
  const credits = useCredits()
  const [modelName, setModelName] = useState<ModelName>(defaultModel)
  const [backend, setBackend] = useState<BackendChoice>('auto')
  const [confirmed, setConfirmed] = useState<ReadonlySet<ModelName>>(new Set())
  const [pendingModel, setPendingModel] = useState<ModelName>()
  const { state, retry } = useModel(client, modelName, backend)
  const model = state.status === 'ready' ? state.model : undefined

  const [source, setSource] = useState<Source>(defaultSource)
  const [sourceError, setSourceError] = useState('')
  const [sourceSize, setSourceSize] = useState<{ width: number; height: number }>()
  const [settings, setSettings] = useState<Settings>(defaultSettings)
  const [result, setResult] = useState<FrameResult>()
  const [dragging, setDragging] = useState(false)

  const metrics = useRef(new RollingMetrics())
  const [snapshot, setSnapshot] = useState<MetricsSnapshot>(() => metrics.current.snapshot())

  const thresholds = useMemo<Thresholds>(
    () => ({ confidence: settings.confidence, iouThreshold: settings.iouThreshold, hierarchyThreshold: settings.hierarchyThreshold, maxDetections: settings.limit ? settings.maxDetections : 100 }),
    [settings.confidence, settings.iouThreshold, settings.hierarchyThreshold, settings.limit, settings.maxDetections],
  )

  // A new source or model starts with fresh results and metrics.
  useEffect(() => {
    setResult(undefined)
    metrics.current.reset()
    setSnapshot(metrics.current.snapshot())
  }, [source, model])

  useEffect(() => {
    if (!source.local) return
    return () => URL.revokeObjectURL(source.url)
  }, [source])

  // Let the rolling FPS decay while a video plays without new results.
  useEffect(() => {
    if (source.kind !== 'video') return
    const timer = setInterval(() => setSnapshot(metrics.current.snapshot()), 500)
    return () => clearInterval(timer)
  }, [source.kind])

  const onResult = useCallback((next: FrameResult, kind: ResultKind) => {
    if (kind !== 'refine') metrics.current.record(next.timings)
    setResult(next)
    setSnapshot(metrics.current.snapshot())
  }, [])
  const onDrop = useCallback((count: number) => metrics.current.drop(count), [])
  const onError = useCallback((message: string) => setSourceError(message), [])

  function open(next: Source) {
    setSourceError('')
    setSourceSize(undefined)
    setSource(next)
  }

  function openFile(file: File) {
    const next = fromFile(file)
    if (typeof next === 'string') setSourceError(next)
    else open(next)
  }

  function chooseModel(name: ModelName) {
    if (name === modelName) return
    if (isLarge(entry(name)) && !confirmed.has(name)) setPendingModel(name)
    else setModelName(name)
  }

  const stageProps = { client, model, thresholds, onResult, onError, onSize: setSourceSize }
  const overlay = <DetectionOverlay frame={result} showBoxes={settings.showBoxes} showLabels={settings.showLabels} />
  const credit = source.credit ? credits[source.credit] : undefined

  return (
    <>
      <header className="border-b bg-white/80 backdrop-blur">
        <div className="wrap flex h-14 items-center gap-3">
          <span className="relative grid size-8 place-items-center rounded-[9px] bg-primary text-white">
            <Scan size={22} strokeWidth={2.25} />
            <span className="absolute size-2 rounded-[2px] bg-white" />
          </span>
          <span className="text-lg font-bold tracking-tight">YOLO.js</span>
          <span className="hidden border-l pl-3 text-sm text-muted-foreground sm:block">Playground</span>
          <a className="ml-auto flex items-center gap-1 text-sm font-medium text-muted-foreground hover:text-primary" href="https://github.com/hiddentn/yolo.js" target="_blank" rel="noreferrer">
            GitHub <ArrowUpRight size={16} />
          </a>
        </div>
      </header>

      <main className="wrap space-y-4 py-5 md:py-8">
        <div>
          <h1 className="text-2xl font-semibold tracking-[-0.03em] sm:text-3xl">Object detection playground</h1>
          <p className="mt-1.5 text-sm text-muted-foreground">Darknet YOLO models run on your device in a Web Worker. Images and videos never leave the browser.</p>
        </div>

        <SourcePicker source={source} onSample={open} onFile={openFile} />

        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_21rem]">
          <section
            aria-label="Preview"
            data-testid="stage"
            data-source={source.kind}
            className={cn('panel relative min-w-0 lg:col-start-1', dragging && 'ring-2 ring-primary')}
            onDragOver={(event) => {
              if (!event.dataTransfer.types.includes('Files')) return
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false)
            }}
            onDrop={(event) => {
              event.preventDefault()
              setDragging(false)
              const file = event.dataTransfer.files[0]
              if (file) openFile(file)
            }}
          >
            {source.kind === 'image' ? (
              <ImageStage key={source.url} url={source.url} name={source.name} {...stageProps}>
                {overlay}
                <StageStatus state={state} pending={!result && !sourceError} onRetry={retry} />
              </ImageStage>
            ) : (
              <VideoStage key={source.url} url={source.url} name={source.name} onDrop={onDrop} {...stageProps}>
                {overlay}
                <StageStatus state={state} pending={false} onRetry={retry} />
              </VideoStage>
            )}
            {dragging && (
              <div className="pointer-events-none absolute inset-0 grid place-items-center bg-primary/10">
                <span className="flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-sm font-medium shadow">
                  <Upload className="size-4 text-primary" /> Drop an image or video
                </span>
              </div>
            )}
            <div className="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 border-t px-4 py-2.5 text-sm">
              {source.kind === 'image' ? <ImageIcon className="size-4 shrink-0 text-muted-foreground" /> : <Film className="size-4 shrink-0 text-muted-foreground" />}
              <span className="min-w-0 truncate font-medium" title={source.name}>
                {source.name}
              </span>
              {sourceSize && (
                <span className="shrink-0 text-xs text-muted-foreground tabular-nums">
                  {sourceSize.width}×{sourceSize.height}
                </span>
              )}
              {credit && (
                <span className="w-full truncate text-xs text-muted-foreground sm:ml-auto sm:w-auto" title={credit.text}>
                  {credit.href ? (
                    <a href={credit.href} target="_blank" rel="noreferrer" className="underline-offset-2 hover:text-primary hover:underline">
                      {credit.text}
                    </a>
                  ) : (
                    credit.text
                  )}
                </span>
              )}
            </div>
            {sourceError && (
              <div className="border-t p-3">
                <Alert variant="destructive" className="border-destructive/20 bg-destructive/5">
                  <CircleAlert />
                  <AlertTitle>Could not use this source</AlertTitle>
                  <AlertDescription className="wrap-anywhere">{sourceError}</AlertDescription>
                  <AlertAction>
                    <Button variant="ghost" size="icon-sm" aria-label="Dismiss" onClick={() => setSourceError('')}>
                      <X />
                    </Button>
                  </AlertAction>
                </Alert>
              </div>
            )}
          </section>

          <aside className="flex min-w-0 flex-col gap-4 lg:col-start-2 lg:row-span-2 lg:row-start-1" aria-label="Settings">
            <ModelPanel name={modelName} state={state} availability={availability} backend={backend} info={info} onModelChange={chooseModel} onBackendChange={setBackend} />
            <SettingsPanel settings={settings} tree={entry(modelName).tree} onChange={(changes) => setSettings((current) => ({ ...current, ...changes }))} />
          </aside>

          <div className="grid min-w-0 gap-4 lg:col-start-1 xl:grid-cols-2">
            <MetricsPanel metrics={snapshot} model={model} inferences={result?.inferences ?? 0} sourceSize={sourceSize} video={source.kind === 'video'} />
            <DetectionList detections={result?.detections} pending={!model} />
          </div>
        </div>
      </main>

      <LargeModelDialog
        model={pendingModel ? entry(pendingModel) : undefined}
        onCancel={() => setPendingModel(undefined)}
        onConfirm={() => {
          if (!pendingModel) return
          setConfirmed((current) => new Set(current).add(pendingModel))
          setModelName(pendingModel)
          setPendingModel(undefined)
        }}
      />
    </>
  )
}

function StageStatus({ state, pending, onRetry }: { state: ReturnType<typeof useModel>['state']; pending: boolean; onRetry: () => void }) {
  if (state.status === 'error') {
    return (
      <div className="absolute inset-0 grid place-items-center bg-black/40 p-4">
        <Alert variant="destructive" className="max-h-full w-full max-w-md overflow-auto p-4 shadow-lg">
          <CircleAlert />
          <AlertTitle>Could not load {entry(state.name).title}</AlertTitle>
          <AlertDescription className="wrap-anywhere">{state.error}</AlertDescription>
          <div className="col-start-2 mt-3">
            <Button variant="outline" className="text-foreground" onClick={onRetry}>
              <RotateCw /> Retry
            </Button>
          </div>
        </Alert>
      </div>
    )
  }
  const label = state.status === 'loading' ? loadingLabel(state) : pending ? 'Detecting objects…' : ''
  if (!label) return null
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center px-3">
      <div role="status" className="flex items-center gap-2 rounded-full bg-white/95 px-3.5 py-2 text-sm shadow-md">
        <LoaderCircle className="size-4 animate-spin text-primary" /> {label}
      </div>
    </div>
  )
}
