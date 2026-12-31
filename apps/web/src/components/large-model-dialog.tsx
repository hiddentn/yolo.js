import { Download, TriangleAlert } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import type { CatalogEntry } from '@/modules/detector/catalog'
import { formatBytes } from '@/lib/format'

interface Props {
  model?: CatalogEntry
  onConfirm: () => void
  onCancel: () => void
}

/** Confirm before downloading a graph of hundreds of megabytes. */
export function LargeModelDialog({ model, onConfirm, onCancel }: Props) {
  return (
    <Dialog open={!!model} onOpenChange={(open) => !open && onCancel()}>
      {model && (
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <TriangleAlert className="size-4 text-amber-600" />
              Download {model.title}?
            </DialogTitle>
            <DialogDescription>
              {model.title} is a {formatBytes(model.bytes)} download that runs entirely in this tab. Loading can briefly need over {formatBytes(model.bytes * 3)} of memory, and inference takes
              {model.bytes > 500_000_000 ? ' several seconds' : ' around a second or more'} per frame on WebAssembly. Video detection will be slow.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={onCancel}>
              Cancel
            </Button>
            <Button onClick={onConfirm}>
              <Download /> Download {formatBytes(model.bytes)}
            </Button>
          </DialogFooter>
        </DialogContent>
      )}
    </Dialog>
  )
}
