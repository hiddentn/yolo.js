import { useId } from 'react'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'

export interface Settings {
  confidence: number
  iouThreshold: number
  hierarchyThreshold: number
  limit: boolean
  maxDetections: number
  showBoxes: boolean
  showLabels: boolean
}

export const defaultSettings: Settings = { confidence: 0.25, iouThreshold: 0.45, hierarchyThreshold: 0.5, limit: false, maxDetections: 20, showBoxes: true, showLabels: true }

interface Props {
  settings: Settings
  tree: boolean
  onChange: (changes: Partial<Settings>) => void
}

const single = (value: number | readonly number[]) => (typeof value === 'number' ? value : value[0]!)

function Range({ label, hint, value, min, max, format, onChange }: { label: string; hint: string; value: number; min: number; max: number; format: (value: number) => string; onChange: (value: number) => void }) {
  const id = useId()
  return (
    <div>
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <label id={id} className="text-sm font-medium">
          {label}
        </label>
        <output aria-labelledby={id} className="rounded-md bg-secondary px-1.5 py-0.5 text-xs font-semibold text-secondary-foreground tabular-nums">
          {format(value)}
        </output>
      </div>
      <Slider aria-label={label} min={min} max={max} value={value} onValueChange={(next) => onChange(single(next))} />
      <p className="mt-1.5 text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  const id = useId()
  return (
    <div className="flex items-center justify-between gap-3">
      <label htmlFor={id} className="text-sm">
        {label}
      </label>
      <Switch id={id} aria-label={label} checked={checked} onCheckedChange={onChange} />
    </div>
  )
}

const percent = (value: number) => `${value}%`

export function SettingsPanel({ settings, tree, onChange }: Props) {
  return (
    <section aria-labelledby="settings-heading" className="panel space-y-5 p-5">
      <h2 id="settings-heading" className="panel-title">
        Detection
      </h2>
      <Range label="Confidence" hint="Minimum class score for a box." min={5} max={100} value={Math.round(settings.confidence * 100)} format={percent} onChange={(value) => onChange({ confidence: value / 100 })} />
      <Range
        label="IoU threshold"
        hint="Overlap above which same-class boxes are merged."
        min={0}
        max={100}
        value={Math.round(settings.iouThreshold * 100)}
        format={percent}
        onChange={(value) => onChange({ iouThreshold: value / 100 })}
      />
      {tree && (
        <Range
          label="Hierarchy threshold"
          hint="YOLO9000 descends the WordTree while the path probability exceeds this."
          min={0}
          max={100}
          value={Math.round(settings.hierarchyThreshold * 100)}
          format={percent}
          onChange={(value) => onChange({ hierarchyThreshold: value / 100 })}
        />
      )}
      <div className="space-y-3">
        <Toggle label="Limit detections" checked={settings.limit} onChange={(limit) => onChange({ limit })} />
        {settings.limit && (
          <Range label="Max detections" hint="Keep the highest-scoring boxes." min={1} max={100} value={settings.maxDetections} format={String} onChange={(maxDetections) => onChange({ maxDetections })} />
        )}
      </div>
      <div className="space-y-3 border-t pt-4">
        <Toggle label="Show boxes" checked={settings.showBoxes} onChange={(showBoxes) => onChange({ showBoxes })} />
        <Toggle label="Show labels" checked={settings.showLabels} onChange={(showLabels) => onChange({ showLabels })} />
      </div>
    </section>
  )
}
