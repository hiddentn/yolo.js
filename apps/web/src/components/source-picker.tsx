import { Film, FolderOpen, Image as ImageIcon } from 'lucide-react'
import { useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { sampleImages, sampleVideos, type Source, type SourceKind } from '@/lib/sources'
import { cn } from '@/lib/utils'

interface Props {
  source: Source
  onSample: (source: Source) => void
  onFile: (file: File) => void
}

function Tile({ active, onClick, label, children }: { active: boolean; onClick: () => void; label: string; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      aria-label={label}
      onClick={onClick}
      className={cn(
        'group flex shrink-0 items-center gap-2.5 rounded-xl border bg-white p-1.5 pr-3 text-left text-sm shadow-xs transition outline-none hover:border-primary/40 focus-visible:ring-3 focus-visible:ring-ring/40',
        active && 'border-primary ring-1 ring-primary',
      )}
    >
      {children}
    </button>
  )
}

export function SourcePicker({ source, onSample, onFile }: Props) {
  const picker = useRef<HTMLInputElement>(null)
  const [tab, setTab] = useState<SourceKind>(source.kind)

  return (
    <div className="panel flex flex-col gap-3 p-3 sm:flex-row sm:items-center">
      <Tabs value={tab} onValueChange={(value) => value && setTab(value as SourceKind)} className="min-w-0 flex-1 gap-0 sm:flex-row! sm:items-center sm:gap-3">
        <TabsList aria-label="Sample type" className="shrink-0">
          <TabsTrigger value="image" className="px-2.5">
            <ImageIcon /> Images
          </TabsTrigger>
          <TabsTrigger value="video" className="px-2.5">
            <Film /> Videos
          </TabsTrigger>
        </TabsList>
        <TabsContent value="image" className="min-w-0">
          <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pt-3 pb-1 sm:pt-1" role="group" aria-label="Sample images">
            {sampleImages.map((sample) => (
              <Tile key={sample.url} label={`Sample image ${sample.title}`} active={!source.local && source.url === sample.url} onClick={() => onSample(sample)}>
                <img src={sample.url} alt="" className="size-9 rounded-lg object-cover" loading="lazy" />
                <span className="font-medium">{sample.title}</span>
              </Tile>
            ))}
          </div>
        </TabsContent>
        <TabsContent value="video" className="min-w-0">
          <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pt-3 pb-1 sm:pt-1" role="group" aria-label="Sample videos">
            {sampleVideos.map((sample) => (
              <Tile key={sample.url} label={`Sample video ${sample.title}`} active={!source.local && source.url === sample.url} onClick={() => onSample(sample)}>
                <span className="grid size-9 place-items-center rounded-lg bg-linear-to-br from-indigo-500 to-violet-600 text-white">
                  <Film className="size-4" />
                </span>
                <span className="flex flex-col leading-tight">
                  <span className="font-medium">{sample.title}</span>
                  <span className="text-xs text-muted-foreground">{sample.detail}</span>
                </span>
              </Tile>
            ))}
          </div>
        </TabsContent>
      </Tabs>
      <input
        ref={picker}
        type="file"
        accept="image/*,video/*"
        hidden
        aria-label="Open an image or video file"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0]
          if (file) onFile(file)
          event.currentTarget.value = ''
        }}
      />
      <Button variant="outline" size="lg" className="h-10 shrink-0 gap-2 px-3.5" onClick={() => picker.current?.click()}>
        <FolderOpen /> Open file
      </Button>
    </div>
  )
}
