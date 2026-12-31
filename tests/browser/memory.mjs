import { readdirSync, readFileSync } from 'node:fs'

/** Resident memory of all descendants of a process (excluding itself), in bytes (Linux only). */
export function treeRss(root) {
  if (process.platform !== 'linux' || !root) return undefined
  const children = new Map()
  const rss = new Map()
  for (const entry of readdirSync('/proc')) {
    if (!/^\d+$/.test(entry)) continue
    try {
      const status = readFileSync(`/proc/${entry}/status`, 'utf8')
      const parent = Number(/^PPid:\s+(\d+)/m.exec(status)?.[1])
      const resident = Number(/^VmRSS:\s+(\d+)/m.exec(status)?.[1] ?? 0) * 1024
      rss.set(Number(entry), resident)
      if (!children.has(parent)) children.set(parent, [])
      children.get(parent).push(Number(entry))
    } catch {
      // The process exited while scanning.
    }
  }
  let total = -(rss.get(root) ?? 0)
  const stack = [root]
  while (stack.length) {
    const pid = stack.pop()
    total += rss.get(pid) ?? 0
    stack.push(...(children.get(pid) ?? []))
  }
  return total
}

/**
 * Sample the memory of every browser process launched by this test worker until
 * stopped; reports the baseline, peak and final value.
 */
export function sampler(interval = 100) {
  const pid = process.pid
  const first = treeRss(pid)
  if (first === undefined) return { stop: () => undefined }
  let peak = first
  const timer = setInterval(() => {
    peak = Math.max(peak, treeRss(pid) ?? 0)
  }, interval)
  return {
    stop() {
      clearInterval(timer)
      const last = treeRss(pid) ?? 0
      return { baseline: first, peak: Math.max(peak, last), final: last }
    },
  }
}

export const mib = (bytes) => (bytes === undefined ? undefined : Math.round(bytes / 2 ** 20))
