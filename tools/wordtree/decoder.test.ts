import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { endianness } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { decode, headFloats, nms, type Detection } from './decoder.ts';
import { groupedSoftmax, parseTree, propagate, topPrediction } from './wordtree.ts';

const tree = parseTree('a -1\nb -1\nc 0\nd 0\ne 2\n');
const names = ['A', 'B', 'C', 'D', 'E'];
const near = (x: number, expected: number) =>
  assert.ok(Math.abs(x - expected) < 1e-6, `${x} vs ${expected}`);

test('tree rows are topological and siblings must be contiguous', () => {
  assert.deepEqual(tree.child, [1, -1, 2, -1, -1]);
  assert.deepEqual(tree.groups, [{ start: 0, end: 2 }, { start: 2, end: 4 }, { start: 4, end: 5 }]);
  for (const invalid of ['', 'a 0', 'a -2', 'a -1\na 0', 'a -1\nb 0\nc -1',
    'a -1\nb 0\nc 1\nd 0', 'a -1\nb x']) {
    assert.throws(() => parseTree(invalid));
  }
});

test('stable strided sibling softmax, singleton, and parent propagation', () => {
  const logits = Float32Array.of(42, 1001, 42, 1000, 42, -1000, 42, -1000, 42, -5000);
  const p = groupedSoftmax(tree, logits, 1, 2);
  near(p[0], 1 / (1 + Math.exp(-1)));
  near(p[0] + p[1], 1);
  assert.deepEqual([...p.slice(2)], [.5, .5, 1]);
  propagate(tree, p);
  near(p[2] + p[3], p[0]);
  near(p[4], p[0] / 2);
});

test('selection uses strict >, first tie, best root fallback, internal node or leaf', () => {
  assert.equal(topPrediction(tree, Float32Array.of(.5, .5, 1, 0, 1), .5), 0);
  assert.equal(topPrediction(tree, Float32Array.of(.2, .8, 1, 0, 1), .9), 1);
  assert.equal(topPrediction(tree, Float32Array.of(1, 0, .5, .5, 1), .5), 0);
  assert.equal(topPrediction(tree, Float32Array.of(1, 0, .5, .5, 1), .49), 4);
  assert.equal(topPrediction(tree, Float32Array.of(1, 0, .1, .9, 1), .5), 3);
});

test('Darknet multiplies propagated values; conditional traversal counts each edge once', () => {
  const values = Float32Array.of(.8, .2, .75, .25, 1);
  assert.equal(topPrediction(tree, values, .5), 4);
  propagate(tree, values);
  near(values[2], .6);
  assert.equal(topPrediction(tree, values, .5), 0); // .8 * .6 = .48
});

const cells = 17 * 17;
const stride = (5 + names.length) * cells;
const image = { width: 320, height: 640 };
function fixture() {
  const raw = new Float32Array(3 * stride);
  for (let a = 0; a < 3; a++) raw.fill(-50, a * stride + 4 * cells, a * stride + 5 * cells);
  return raw;
}

test('NCHW decode uses objectness alone and undoes portrait letterboxing', () => {
  const raw = fixture();
  const offset = stride + 3 * 17 + 5;
  raw[offset + 4 * cells] = Math.log(.3 / .7);
  raw[offset + 5 * cells] = Math.log(4); // .8
  raw[offset + 7 * cells] = Math.log(3); // .75
  const [d] = decode(raw, tree, names, image).detections;
  assert.deepEqual([d.anchor, d.row, d.col, d.classId, d.name], [1, 3, 5, 0, 'A']);
  near(d.score, .3);
  near(d.classProbability!, .8);
  assert.ok(d.score * d.classProbability! < .25);
  near(d.box.x, (5.5 / 17 - .25) * 2);
  near(d.box.y, 3.5 / 17);
  near(d.box.w, 3.00525 * 2 / 17);
  near(d.box.h, 4.31277 / 17);
  const [leaf] = decode(raw, tree, names, { ...image, selection: 'conditional' }).detections;
  assert.equal(leaf.name, 'E');
  near(leaf.classProbability!, .6);
  near(leaf.score, .3);
});

test('objectness cutoff is strict; reject malformed shapes, logits, dimensions and thresholds', () => {
  const raw = fixture();
  raw[4 * cells] = 0;
  assert.equal(decode(raw, tree, names, { ...image, obj: .5 }).beforeNms, 0);
  assert.throws(() => decode(raw.subarray(1), tree, names, image), /length/);
  assert.throws(() => decode(raw, tree, names.slice(1), image), /Name count/);
  assert.throws(() => decode(raw, tree, names, { ...image, width: 0 }), /positive/);
  assert.throws(() => decode(raw, tree, names, { ...image, hier: NaN }), /Thresholds/);
  assert.throws(() => decode(raw, tree, names, { ...image, iou: 1.1 }), /Thresholds/);
  raw[1] = NaN;
  assert.throws(() => decode(raw, tree, names, image), /Non-finite/);
});

test('class-wise NMS ranks by score, keeps other classes and exact IoU ties', () => {
  const box = { x: .5, y: .5, w: .25, h: .25 };
  const d: Detection = {
    anchor: 0, row: 0, col: 0, classId: 0, synset: 'a', name: 'A',
    score: .4, classProbability: 1, box,
  };
  const higher = { ...d, score: .6, classProbability: .2 };
  const different = { ...d, classId: 1, synset: 'b', name: 'B' };
  const apart = { ...d, box: { ...box, x: .9 } };
  assert.deepEqual(nms([d, higher, different, apart], .45), [higher, different, apart]);
  assert.deepEqual(nms([d, higher], 1), [higher, d]);
});

test('CPU overlap corrupts only the first anchor on this head; raw input stays unchanged', () => {
  const raw = fixture();
  raw[4 * cells] = 2;
  raw[stride + 4 * cells] = 2;
  const saved = raw.slice();
  const cpu = decode(raw, tree, names, { ...image, mode: 'cpu' });
  assert.equal(cpu.invalidObjectness, cells);
  assert.deepEqual(cpu.detections.map(d => d.anchor), [1]);
  assert.equal(cpu.detections[0].classProbability, null);
  // The last singleton group overwrites indices [9, 876); the preceding
  // pair starting at 7 writes objectness against a logit 867 floats earlier.
  const temp1 = decode(raw, tree, names, { ...image, mode: 'cpu-temp1', obj: .8, iou: 1 });
  assert.equal(temp1.invalidObjectness, 0);
  const first = temp1.detections.find(d => d.anchor === 0)!;
  assert.equal(temp1.beforeNms, 2);
  near(first.score, 1 / (1 + Math.exp(-2)));
  near(first.box.y, 1 / 17);
  assert.deepEqual(raw, saved);
});

const root = process.env.DARKNET_ROOT ?? join(process.cwd(), '.cache', 'darknet');
test('full-size CLI with pinned 9k data and synthetic dog logits', {
  skip: !process.env.DARKNET_ROOT && !existsSync(join(root, 'data', '9k.tree')),
}, t => {
  const real = parseTree(readFileSync(join(root, 'data', '9k.tree'), 'utf8'));
  assert.equal(real.groups.length, 1846);
  assert.equal(real.parent.length, 9418);
  const raw = new Float32Array(headFloats);
  for (const [a, cell] of [20, 144, 226].entries()) {
    const base = a * 9423 * cells;
    raw.fill(-20, base + 4 * cells, base + 5 * cells);
    [-.4, 1.2, .6, -.2, a + 1].forEach((v, i) => raw[base + cell + i * cells] = v);
    for (let c = 6912; c >= 0; c = real.parent[c]) raw[base + cell + (5 + c) * cells] = 10;
  }
  const dir = mkdtempSync(join(import.meta.dirname, '.fixture-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const head = join(dir, 'head0.bin');
  const bytes = Buffer.from(raw.buffer);
  writeFileSync(head, endianness() === 'LE' ? bytes : bytes.swap32());
  const run = (mode: string) => spawnSync(process.execPath, [
    '--experimental-strip-types', join(import.meta.dirname, 'decode.ts'), '--darknet', root,
    '--head', head, '--width', '1000', '--height', '667', '--mode', mode,
  ], { encoding: 'utf8' });
  // Golden values from the pinned C region and tree functions. For corrected
  // mode only, use softmax_cpu per group with batch=3 and spatial stride=289.
  for (const mode of ['corrected', 'cpu', 'cpu-temp1']) {
    const result = run(mode);
    assert.equal(result.status, 0, result.stderr);
    const decoded = JSON.parse(result.stdout);
    assert.equal(decoded.invalidObjectness, mode === 'cpu' ? 289 : 0);
    assert.equal(decoded.beforeNms, mode === 'corrected' ? 3 : 2);
    assert.deepEqual(decoded.detections.map((d: Detection) => d.anchor),
      mode === 'corrected' ? [2, 1, 0] : [2, 1]);
    const [dog, , first] = decoded.detections;
    assert.deepEqual([dog.classId, dog.synset, dog.name], [6912, 'n02084071', 'dog']);
    near(dog.score, .952574134);
    near(dog.box.x, .317724258);
    near(dog.box.y, .965725958);
    near(dog.box.w, .989008605);
    near(dog.box.h, .696218967);
    if (mode === 'corrected') {
      near(dog.classProbability, .995967448);
      near(first.box.y, -.095047534); // odd vertical padding, no clipping
    } else {
      assert.equal(dog.classProbability, null);
    }
  }
  writeFileSync(head, bytes.subarray(4));
  const bad = run('corrected');
  assert.equal(bad.status, 1);
  assert.match(bad.stderr, /Expected 32678964 bytes/);
});
