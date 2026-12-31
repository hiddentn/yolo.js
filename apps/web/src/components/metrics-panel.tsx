import type { Timings } from '@hiddentn/yolo.js/browser'
import type { LoadedModel } from '@/modules/detector/protocol'
import type { MetricsSnapshot } from '@/lib/metrics'
import { formatMs } from '@/lib/format'

interface Props {
  metrics: MetricsSnapshot
  model?: LoadedModel
  inferences: number
  sourceSize?: { width: number; height: number }
  video: boolean
}

const stages: { key: Exclude<keyof Timings, 'total'>; label: string; color: string }[] = [
  { key: 'read', label: 'Read', color: 'var(--color-chart-1)' },
  { key: 'preprocess', label: 'Preprocess', color: 'var(--color-chart-2)' },
  { key: 'inference', label: 'Inference', color: 'var(--color-chart-3)' },
  { key: 'postprocess', label: 'Postprocess', color: 'var(--color-chart-4)' },
]

function Stat({ label, value, testId }: { label: string; value: string; testId: string }) {
  return (
    <div className="rounded-xl bg-muted/60 px-3 py-2.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-0.5 text-lg font-semibold tracking-tight tabular-nums" data-testid={testId}>
        {value}
      </dd>
    </div>
  )
}

export function MetricsPanel({ metrics, model, inferences, sourceSize, video }: Props) {
  const { timings, fps, processed, dropped } = metrics
  const total = timings ? stages.reduce((sum, { key }) => sum + timings[key], 0) : 0
  return (
    <section aria-labelledby="metrics-heading" className="panel p-5" data-testid="metrics" data-fps={fps.toFixed(2)} data-processed={processed} data-dropped={dropped} data-inferences={inferences}>
      <div className="mb-3 flex items-baseline justify-between gap-2">
        <h2 id="metrics-heading" className="panel-title">
          Performance
        </h2>
        <span className="text-xs text-muted-foreground">{video ? 'Rolling 2 s average' : 'Last analysis'}</span>
      </div>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="FPS" value={video ? fps.toFixed(1) : '—'} testId="fps" />
        <Stat label="Total" value={formatMs(timings?.total)} testId="total-ms" />
        <Stat label="Frames" value={processed.toLocaleString('en')} testId="processed" />
        <Stat label="Dropped" value={dropped.toLocaleString('en')} testId="dropped" />
      </dl>
      <div className="mt-4">
        <div className="flex h-2 overflow-hidden rounded-full bg-muted" aria-hidden>
          {timings && total > 0 && stages.map(({ key, color }) => <div key={key} style={{ width: `${(100 * timings[key]) / total}%`, background: color }} />)}
        </div>
        <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 text-sm sm:grid-cols-4">
          {stages.map(({ key, label, color }) => (
            <div key={key} className="flex items-center justify-between gap-2 sm:flex-col sm:items-start sm:gap-0">
              <dt className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <span className="size-2 rounded-full" style={{ background: color }} />
                {label}
              </dt>
              <dd className="font-medium tabular-nums">{formatMs(timings?.[key])}</dd>
            </div>
          ))}
        </dl>
      </div>
      <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 border-t pt-4 text-sm">
        <dt>Model</dt>
        <dd>{model?.title ?? '—'}</dd>
        <dt>Backend</dt>
        <dd className="uppercase">{model?.backend ?? '—'}</dd>
        <dt>Model input</dt>
        <dd>{model ? `${model.input.width}×${model.input.height} ${model.input.resize}` : '—'}</dd>
        <dt>Source</dt>
        <dd>{sourceSize ? `${sourceSize.width}×${sourceSize.height}` : '—'}</dd>
        <dt>Inferences</dt>
        <dd data-testid="inferences">{inferences}</dd>
      </dl>
    </section>
  )
}
