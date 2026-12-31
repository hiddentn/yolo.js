import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { models } from '../../../packages/yolo/src/core/models.js'

interface Checkpoint {
  graphBytes: number
}

const pinned = JSON.parse(readFileSync(new URL('../../../tools/validation/checkpoints.json', import.meta.url), 'utf8')) as { models: Record<string, Checkpoint> }

describe('model catalog', () => {
  it('lists every pinned checkpoint with its prepared graph size', () => {
    expect(Object.keys(models).sort()).toEqual(Object.keys(pinned.models).sort())
    for (const [name, model] of Object.entries(models)) expect(model.graphBytes, name).toBe(pinned.models[name]!.graphBytes)
  })
})
