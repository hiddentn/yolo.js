import type { ReactNode } from 'react'

/** The letterboxed area that media and its overlay share. */
export function StageBox({ children }: { children: ReactNode }) {
  return <div className="stage-box relative aspect-4/3 max-h-[min(72vh,760px)] w-full overflow-hidden">{children}</div>
}
