import { useEffect, useState, type ReactNode } from 'react'
import { isAbort } from '@/modules/detector/client'
import { errorMessage } from '@/lib/format'
import { useLatest } from '@/lib/use-latest'
import { confidenceFloor, useRefine, type StageProps } from './shared'
import { StageBox } from './stage-box'

interface Props extends StageProps {
  url: string
  name: string
  onSize: (size: { width: number; height: number }) => void
  children?: ReactNode
}

/** Shows a still image and analyzes it once per model; threshold changes only refine. */
export function ImageStage(props: Props) {
  const { client, model, url, name, children } = props
  const [image, setImage] = useState<HTMLImageElement>()
  const [kept, setKept] = useState(false)
  const latest = useLatest(props)

  // Mount with key={url}: a new source starts from a fresh state.
  useEffect(() => {
    if (!client || !model || !image) return
    setKept(false)
    const controller = new AbortController()
    const { signal } = controller
    void (async () => {
      const bitmap = await createImageBitmap(image)
      if (signal.aborted) {
        bitmap.close()
        return
      }
      const result = await client.call('analyze', { image: bitmap, options: latest.current.thresholds, floor: confidenceFloor }, { signal, transfer: [bitmap] })
      if (signal.aborted) return
      latest.current.onResult(result, 'still')
      setKept(true)
    })().catch((error: unknown) => {
      if (!signal.aborted && !isAbort(error)) latest.current.onError(`Could not analyze ${name}. ${errorMessage(error)}`)
    })
    return () => controller.abort()
  }, [client, model, image, name, latest])

  useRefine(props, kept)

  return (
    <StageBox>
      <img
        src={url}
        alt={name}
        draggable={false}
        className="absolute inset-0 size-full object-contain"
        onLoad={(event) => {
          const element = event.currentTarget
          setImage(element)
          latest.current.onSize({ width: element.naturalWidth, height: element.naturalHeight })
        }}
        onError={() => latest.current.onError(`Could not read ${name}. Choose a JPEG, PNG, WebP, GIF or AVIF image, or a WebM or MP4 video.`)}
      />
      {children}
    </StageBox>
  )
}
