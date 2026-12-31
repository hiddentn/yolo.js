import type { Detection } from '@hiddentn/yolo.js/browser'
import { classColor } from '@/lib/colors'

interface Props {
  detections?: readonly Detection[]
  pending: boolean
}

const shown = 50

export function DetectionList({ detections, pending }: Props) {
  const sorted = detections ? [...detections].sort((a, b) => b.score - a.score) : []
  const counts = new Map<string, { count: number; labelIndex: number }>()
  for (const { label, labelIndex } of sorted) counts.set(label, { count: (counts.get(label)?.count ?? 0) + 1, labelIndex })

  return (
    <section aria-labelledby="detections-heading" className="panel flex min-h-0 flex-col p-5">
      <div className="mb-3 flex items-center gap-2">
        <h2 id="detections-heading" className="panel-title">
          Detections
        </h2>
        {detections && (
          <span className="rounded-md bg-muted px-1.5 py-0.5 text-xs font-medium tabular-nums" data-testid="detection-count">
            {detections.length}
          </span>
        )}
      </div>
      {counts.size > 0 && (
        <ul className="mb-3 flex flex-wrap gap-1.5" aria-label="Classes">
          {[...counts].map(([label, { count, labelIndex }]) => (
            <li key={label} className="flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs">
              <span className="size-2 rounded-full" style={{ background: classColor(labelIndex) }} />
              <span className="max-w-40 truncate">{label}</span>
              <span className="text-muted-foreground tabular-nums">{count}</span>
            </li>
          ))}
        </ul>
      )}
      {!detections && <p className="text-sm text-muted-foreground">{pending ? 'Waiting for the model…' : 'No results yet.'}</p>}
      {detections && !detections.length && <p className="text-sm text-muted-foreground">No detections. Lower the confidence or try another source.</p>}
      {sorted.length > 0 && (
        <ol className="-mr-2 max-h-72 space-y-3 overflow-y-auto pr-2" aria-label="Detected objects" data-testid="detections">
          {sorted.slice(0, shown).map((box, index) => {
            const color = classColor(box.labelIndex)
            const score = Math.round(box.score * 100)
            return (
              <li key={index} data-label={box.label}>
                <div className="mb-1.5 flex items-center gap-2 text-sm">
                  <span className="size-2.5 shrink-0 rounded-[3px]" style={{ background: color }} />
                  <span className="truncate font-medium" title={box.synset ? `${box.label} (${box.synset})` : box.label}>
                    {box.label}
                  </span>
                  <span className="ml-auto shrink-0 text-xs text-muted-foreground tabular-nums">
                    {Math.round(box.w)}×{Math.round(box.h)}
                  </span>
                  <span className="w-9 shrink-0 text-right font-medium tabular-nums">{score}%</span>
                </div>
                <div className="h-1 rounded-full bg-muted">
                  <div className="h-full rounded-full" style={{ width: `${score}%`, background: color }} />
                </div>
              </li>
            )
          })}
          {sorted.length > shown && <li className="text-xs text-muted-foreground">and {sorted.length - shown} more</li>}
        </ol>
      )}
    </section>
  )
}
