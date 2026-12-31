export type SourceKind = 'image' | 'video'

export interface Source {
  kind: SourceKind
  name: string
  url: string
  /** A blob URL for a local file, revoked when the source changes. */
  local?: boolean
  /** Key into /videos/credits.json. */
  credit?: string
}

const base = import.meta.env.BASE_URL

export const sampleImages: readonly (Source & { title: string })[] = [
  { kind: 'image', name: 'dog.jpg', title: 'Dog', url: `${base}dog.jpg` },
  { kind: 'image', name: 'horses.png', title: 'Horses', url: `${base}horses.png` },
  { kind: 'image', name: 'person.png', title: 'Person', url: `${base}person.png` },
  { kind: 'image', name: 'scream.png', title: 'The Scream', url: `${base}scream.png` },
]

const webm = typeof document !== 'undefined' && document.createElement('video').canPlayType('video/webm; codecs="vp9"') !== ''
const extension = webm ? 'webm' : 'mp4'

export const sampleVideos: readonly (Source & { title: string; detail: string })[] = [
  { kind: 'video', name: `traffic.${extension}`, title: 'Street traffic', detail: '40 s · 640×480', url: `${base}videos/traffic.${extension}`, credit: 'traffic' },
  { kind: 'video', name: `crosswalk.${extension}`, title: 'Crosswalk', detail: '6 s', url: `${base}videos/crosswalk.${extension}`, credit: 'crosswalk' },
  { kind: 'video', name: `slideshow.${extension}`, title: 'Slideshow', detail: '8 s · 768×576', url: `${base}videos/slideshow.${extension}`, credit: 'slideshow' },
]

export const defaultSource = sampleImages[0]!

const videoExtensions = /\.(webm|mp4|m4v|mov|ogv|ogg|mkv)$/i

/** Open a local file as a source, or explain why it cannot be used. */
export function fromFile(file: File): Source | string {
  const kind: SourceKind | undefined = file.type.startsWith('video/') || (!file.type && videoExtensions.test(file.name)) ? 'video' : file.type.startsWith('image/') || !file.type ? 'image' : undefined
  if (!kind) return `${file.name} is not an image or a video. Choose a JPEG, PNG, WebP or GIF image, or a WebM or MP4 video.`
  return { kind, name: file.name, url: URL.createObjectURL(file), local: true }
}

export interface Credit {
  text: string
  href?: string
}

/** Parse "Title, Author, License, URL" credits. */
export function parseCredit(value: string): Credit {
  const parts = value.split(', ')
  const last = parts.at(-1)
  return last?.startsWith('http') ? { text: parts.slice(0, -1).join(', '), href: last } : { text: value }
}
