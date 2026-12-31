import { ChevronLeft, ChevronRight, Pause, Play, Repeat, RotateCcw } from 'lucide-react'
import type { RefObject } from 'react'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { Toggle } from '@/components/ui/toggle'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { formatTime } from '@/lib/format'

export interface PlaybackState {
  playing: boolean
  time: number
  duration: number
  rate: number
  loop: boolean
  /** Estimated frame duration in seconds, for frame stepping. */
  frame: number
}

const rates = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
const rateItems = rates.map((rate) => ({ value: String(rate), label: `${rate}×` }))

interface Props {
  video: RefObject<HTMLVideoElement | null>
  state: PlaybackState
  ready: boolean
  onLoopChange: (loop: boolean) => void
}

function IconButton({ label, onClick, disabled, children }: { label: string; onClick: () => void; disabled?: boolean; children: React.ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger render={<Button variant="ghost" size="icon" aria-label={label} disabled={disabled} onClick={onClick} />}>{children}</TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  )
}

export function VideoControls({ video, state, ready, onLoopChange }: Props) {
  const { playing, time, duration, rate, loop, frame } = state
  const seekable = ready && Number.isFinite(duration) && duration > 0

  function step(direction: 1 | -1) {
    const element = video.current
    if (!element) return
    element.pause()
    element.currentTime = Math.min(duration, Math.max(0, element.currentTime + direction * frame))
  }

  return (
    <div className="flex flex-col gap-2 border-t px-3 pt-3 pb-2" role="group" aria-label="Playback">
      <div className="flex items-center gap-3">
        <span className="w-12 text-xs text-muted-foreground tabular-nums" aria-hidden>
          {formatTime(time)}
        </span>
        <Slider
          aria-label="Seek"
          min={0}
          max={seekable ? duration : 1}
          step={0.01}
          disabled={!seekable}
          value={Math.min(time, seekable ? duration : 0)}
          onValueChange={(value) => {
            const element = video.current
            const next = typeof value === 'number' ? value : value[0]!
            if (element && Number.isFinite(next)) element.currentTime = next
          }}
        />
        <span className="w-12 text-right text-xs text-muted-foreground tabular-nums" aria-hidden>
          {formatTime(duration)}
        </span>
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <Button
          size="sm"
          className="h-8 min-w-21 gap-1.5"
          disabled={!ready}
          aria-label={playing ? 'Pause' : 'Play'}
          onClick={() => {
            const element = video.current
            if (!element) return
            if (element.paused) void element.play().catch(() => {})
            else element.pause()
          }}
        >
          {playing ? <Pause /> : <Play />}
          {playing ? 'Pause' : 'Play'}
        </Button>
        <IconButton
          label="Restart"
          disabled={!ready}
          onClick={() => {
            const element = video.current
            if (element) element.currentTime = 0
          }}
        >
          <RotateCcw />
        </IconButton>
        <IconButton label="Previous frame" disabled={!ready || playing} onClick={() => step(-1)}>
          <ChevronLeft />
        </IconButton>
        <IconButton label="Next frame" disabled={!ready || playing} onClick={() => step(1)}>
          <ChevronRight />
        </IconButton>
        <div className="ml-auto flex items-center gap-1">
          <Tooltip>
            <TooltipTrigger render={<Toggle aria-label="Loop" pressed={loop} onPressedChange={onLoopChange} className="aria-pressed:bg-secondary aria-pressed:text-secondary-foreground" />}>
              <Repeat />
            </TooltipTrigger>
            <TooltipContent>Loop</TooltipContent>
          </Tooltip>
          <Select
            items={rateItems}
            value={String(rate)}
            onValueChange={(value) => {
              const element = video.current
              if (element && value) element.playbackRate = Number(value)
            }}
          >
            <SelectTrigger size="sm" aria-label="Playback speed" className="w-20 tabular-nums">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {rateItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>
    </div>
  )
}
