import { CircleAlert, CircleCheck, Cpu, Gauge, Info, LoaderCircle, Timer, Zap } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { catalog, entry, isLarge, type Availability, type ModelName } from '@/modules/detector/catalog'
import type { BackendChoice, WorkerInfo } from '@/modules/detector/protocol'
import type { ModelState } from '@/modules/detector/use-detector'
import { formatBytes, formatMs } from '@/lib/format'

interface Props {
  name: ModelName
  state: ModelState
  availability: Partial<Record<ModelName, Availability>>
  backend: BackendChoice
  info?: WorkerInfo
  onModelChange: (name: ModelName) => void
  onBackendChange: (backend: BackendChoice) => void
}

const items = catalog.map(({ name, title }) => ({ value: name, label: title }))

const backends: { value: BackendChoice; label: string }[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'webgpu', label: 'WebGPU' },
  { value: 'wasm', label: 'WASM' },
]

const backendNames = { webgpu: 'WebGPU', wasm: 'WebAssembly' }

export function loadingLabel(state: Extract<ModelState, { status: 'loading' }>) {
  const { title } = entry(state.name)
  if (state.phase === 'warmup') return `Warming up ${title}…`
  if (state.phase === 'initialize') return `Verifying and compiling ${title}…`
  if (!state.total) return `Downloading ${title}…`
  return `Downloading ${title}… ${Math.floor((100 * state.loaded) / state.total)}%`
}

function StatusBadge({ state }: { state: ModelState }) {
  if (state.status === 'ready')
    return (
      <Badge variant="secondary" className="bg-emerald-50 text-emerald-700">
        <CircleCheck /> Ready
      </Badge>
    )
  if (state.status === 'error')
    return (
      <Badge variant="destructive">
        <CircleAlert /> Failed
      </Badge>
    )
  return (
    <Badge variant="secondary">
      <LoaderCircle className="animate-spin" /> Loading
    </Badge>
  )
}

export function ModelPanel({ name, state, availability, backend, info, onModelChange, onBackendChange }: Props) {
  const selected = entry(name)
  const ready = state.status === 'ready' ? state.model : undefined
  const threads = info ? (info.crossOriginIsolated ? `${info.threads} threads` : 'Off (not cross-origin isolated)') : '—'

  return (
    <section aria-labelledby="model-heading" className="panel p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 id="model-heading" className="panel-title">
          Model
        </h2>
        <StatusBadge state={state} />
      </div>
      <Select items={items} value={name} onValueChange={(value) => value && onModelChange(value as ModelName)}>
        <SelectTrigger aria-label="Model" className="h-10 w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="min-w-72">
          {catalog.map((model) => (
            <SelectItem key={model.name} value={model.name} label={model.title} className="py-1.5">
              <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="flex items-center gap-1.5 font-medium">
                  {model.title}
                  {availability[model.name] === 'missing' && (
                    <Badge variant="destructive" className="h-4 px-1.5 text-[10px]">
                      Not prepared
                    </Badge>
                  )}
                  {isLarge(model) && availability[model.name] !== 'missing' && (
                    <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
                      Large
                    </Badge>
                  )}
                </span>
                <span className="text-xs text-muted-foreground">
                  {model.dataset} · {model.input}px · {formatBytes(model.bytes)}
                </span>
              </span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <p className="mt-2 text-xs text-muted-foreground">
        {selected.family} · {selected.dataset} · {selected.classes.toLocaleString('en')} classes · {selected.input}×{selected.input} · {formatBytes(ready?.bytes ?? selected.bytes)}
      </p>
      {availability[name] === 'missing' && state.status !== 'ready' && (
        <p className="mt-2 flex gap-1.5 text-xs text-destructive">
          <Info className="mt-px size-3.5 shrink-0" />
          <span>
            Not found on this server. Run <code className="rounded bg-muted px-1">pnpm model:prepare {name}</code>.
          </span>
        </p>
      )}
      {state.status === 'loading' && (
        <Progress value={state.phase === 'download' && state.total ? (100 * state.loaded) / state.total : null} aria-label="Model download" className="mt-3 gap-1.5">
          <span className="flex w-full justify-between text-xs text-muted-foreground">
            <span>{loadingLabel(state)}</span>
            {state.phase === 'download' && (
              <span className="tabular-nums">
                {formatBytes(state.loaded)}
                {state.total ? ` / ${formatBytes(state.total)}` : ''}
              </span>
            )}
          </span>
        </Progress>
      )}

      <h3 id="backend-heading" className="mt-5 mb-2 text-xs font-medium text-muted-foreground">
        Backend
      </h3>
      <ToggleGroup
        aria-labelledby="backend-heading"
        variant="outline"
        spacing={0}
        className="w-full"
        value={[backend]}
        onValueChange={(value) => {
          const next = value[0] as BackendChoice | undefined
          if (next) onBackendChange(next)
        }}
      >
        {backends.map(({ value, label }) => (
          <ToggleGroupItem key={value} value={value} className="flex-1 aria-pressed:bg-secondary aria-pressed:text-secondary-foreground">
            {label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>

      <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-3 gap-y-2 text-sm">
        <dt>
          <Cpu /> Active
        </dt>
        <dd data-testid="active-backend">{ready ? backendNames[ready.backend] : '—'}</dd>
        <dt>
          <Zap /> WASM threads
        </dt>
        <dd title={info?.crossOriginIsolated ? 'The page is cross-origin isolated, so ONNX Runtime can use SharedArrayBuffer threads' : undefined}>{threads}</dd>
        <dt>
          <Timer /> Load time
        </dt>
        <dd>{ready ? formatMs(ready.loadMs) : '—'}</dd>
        <dt>
          <Gauge /> Warm-up
        </dt>
        <dd>{ready ? formatMs(ready.warmupMs) : '—'}</dd>
      </dl>
      {ready && ready.fallbacks.length > 0 && (
        <ul className="mt-3 space-y-1.5 rounded-lg bg-muted/70 p-2.5 text-xs text-muted-foreground" aria-label="Backend fallbacks">
          {ready.fallbacks.map((fallback) => (
            <li key={fallback.backend} className="flex gap-1.5 wrap-anywhere">
              <Info className="mt-px size-3.5 shrink-0" />
              <span>
                <span className="font-medium text-foreground">{backendNames[fallback.backend]}:</span> {fallback.error}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
