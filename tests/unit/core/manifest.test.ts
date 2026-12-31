import { createHash } from 'node:crypto'
import { expect, test } from 'vitest'
import { parseManifest } from '../../../packages/yolo/src/core/manifest.js'
import { coco, smallTree, tinyV1, tinyV2, tinyV3, voc } from '../helpers.js'

test('label fixtures match the pinned Darknet names files', () => {
  const digest = (names: string[]) =>
    createHash('sha256')
      .update(`${names.join('\n')}\n`)
      .digest('hex')
  expect(digest(coco)).toBe('634a1132eb33f8091d60f2c346ababe8b905ae08387037aed883953b7329af84')
  expect(digest(voc)).toBe('f14861775969fd006b382e005f96dc811ef062ea4a37356efb70d7775e90f743')
})

test.each([tinyV3(), tinyV2(), smallTree(), tinyV1(), tinyV1(3)])('accepts consistent $name manifests and keeps provenance', (manifest) => {
  const parsed = parseManifest({ ...manifest, source: { cfgSha256: 'x' }, extra: true })
  expect(parsed).toEqual({ ...manifest, source: { cfgSha256: 'x' } })
})

const v3 = tinyV3()
test.each<[string, Record<string, unknown>]>([
  ['version', { version: 1 }],
  ['format', { format: 'other' }],
  ['name', { name: '../x' }],
  ['file traversal', { file: '../model.onnx' }],
  ['absolute file', { file: '/etc/file.onnx' }],
  ['remote file', { file: 'https://example.org/model.onnx' }],
  ['digest', { sha256: 'bogus' }],
  ['bytes', { bytes: 0 }],
  ['labels', { labels: [] }],
  ['empty label', { labels: [...coco.slice(1), ''] }],
  ['label count', { labels: coco.slice(1) }],
  ['layout', { input: { ...v3.input, layout: 'NHWC' } }],
  ['resize', { input: { ...v3.input, resize: 'stretch' } }],
  ['duplicate outputs', { outputs: [v3.outputs[0], v3.outputs[0]] }],
  ['batch', { outputs: [{ name: 'head0', shape: [2, 255, 13, 13] }, v3.outputs[1]] }],
  ['masks', { head: { ...v3.head, masks: [[3, 4, 5]] } }],
  [
    'mask range',
    {
      head: {
        ...v3.head,
        masks: [
          [3, 4, 6],
          [0, 1, 2],
        ],
      },
    },
  ],
  [
    'repeated anchor',
    {
      head: {
        ...v3.head,
        masks: [
          [3, 4, 5],
          [0, 1, 5],
        ],
      },
    },
  ],
  ['anchors', { head: { ...v3.head, anchors: [[10, -1]] } }],
  ['head type', { head: { type: 'ssd' } }],
])('rejects an invalid %s', (_, change) => {
  expect(() => parseManifest({ ...v3, ...change })).toThrow(/Invalid model manifest/)
})

test('rejects inconsistent region, tree and detection heads', () => {
  const v2 = tinyV2()
  expect(() => parseManifest({ ...v2, outputs: [{ name: 'head0', shape: [1, 420, 13, 13] }] })).toThrow(/region/)
  const tree = smallTree()
  expect(() => parseManifest({ ...tree, head: { ...tree.head, parents: [-1, -1, 0, 1, 0] } })).toThrow(/noncontiguous/)
  expect(() => parseManifest({ ...tree, head: { ...tree.head, parents: [-1, -1, 0, 0, 4] } })).toThrow(/parent/)
  expect(() => parseManifest({ ...tree, head: { ...tree.head, synsets: ['a'] } })).toThrow(/synset/)
  const v1 = tinyV1()
  expect(() => parseManifest({ ...v1, head: { ...v1.head, boxes: 3 } })).toThrow(/detection/)
  expect(() => parseManifest({ ...v1, input: { ...v1.input, resize: 'letterbox' } })).toThrow(/direct resizing/)
})
