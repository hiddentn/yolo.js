// Draw labeled boxes onto an image with Sharp.
// Usage: node examples/node/annotate.mjs [image] [output.png] [--model yolov3-tiny]
import { parseArgs } from 'node:util'
import sharp from 'sharp'
import { createDetector } from '@hiddentn/yolo.js/node'

const { values, positionals } = parseArgs({ allowPositionals: true, options: { model: { type: 'string', default: 'yolov3-tiny' } } })
const input = positionals[0] ?? new URL('../../.cache/example/dog.jpg', import.meta.url).pathname
const output = positionals[1] ?? 'annotated.png'
const colors = ['#1766eb', '#8239df', '#00876d', '#d54719', '#c52b71', '#b7791f']
const escape = (text) => text.replace(/[<>&"]/g, (c) => `&#${c.charCodeAt(0)};`)

await using detector = await createDetector({ model: new URL(`../../.cache/example/models/${values.model}.json`, import.meta.url) })
// Detect on the same oriented pixels that are drawn.
const { data, info } = await sharp(input).autoOrient().removeAlpha().raw().toBuffer({ resolveWithObject: true })
const boxes = await detector.detect({ data, width: info.width, height: info.height })
const shapes = boxes.map((box) => {
  const color = colors[box.labelIndex % colors.length]
  const text = `${escape(box.label)} ${Math.round(box.score * 100)}%`
  const y = Math.max(box.y, 18)
  return `<rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" fill="none" stroke="${color}" stroke-width="3"/>
    <rect x="${box.x}" y="${y - 18}" width="${text.length * 8 + 8}" height="18" fill="${color}"/>
    <text x="${box.x + 4}" y="${y - 5}" font-family="sans-serif" font-size="13" fill="#fff">${text}</text>`
})
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${info.width}" height="${info.height}">${shapes.join('')}</svg>`
await sharp(data, { raw: info })
  .composite([{ input: Buffer.from(svg) }])
  .png()
  .toFile(output)
console.log(`${boxes.length} detections from ${detector.model.title} written to ${output}`)
