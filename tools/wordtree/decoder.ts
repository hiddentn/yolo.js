import { groupedSoftmax, propagate, softmax, topPrediction, type WordTree } from './wordtree.ts';

// cfg/yolo9000.cfg: one pre-region [1, 3*(5+9418), 17, 17] head.
const grid = 17;
const spatial = grid * grid;
const net = 544;
const anchors = [[0.77871, 1.14074], [3.00525, 4.31277], [9.22725, 9.61974]];
export const classes = 9418;
export const headFloats = anchors.length * (5 + classes) * spatial;
const f = Math.fround;
const sigmoid = (x: number) => f(1 / (1 + Math.exp(-x)));

export type Options = {
  width: number;
  height: number;
  mode?: 'corrected' | 'cpu' | 'cpu-temp1';
  selection?: 'darknet' | 'conditional';
  obj?: number;
  hier?: number;
  iou?: number;
};
export type Box = { x: number; y: number; w: number; h: number };
export type Detection = {
  anchor: number; row: number; col: number;
  classId: number; synset: string; name: string;
  score: number; classProbability: number | null;
  box: Box;
};

// Diagnostic reproduction of forward_region_layer's #ifndef GPU branch.
// It writes overlapping groups at *scalar* offsets, including the first
// anchor's activated coordinates/objectness. Always read from the raw head.
function cpuRegion(raw: Float32Array, tree: WordTree, temperature: 0 | 1) {
  const output = raw.slice();
  const anchorStride = (5 + tree.parent.length) * spatial;
  for (let a = 0; a < anchors.length; a++) {
    for (const channel of [0, 1, 4]) {
      const base = a * anchorStride + channel * spatial;
      for (let i = base; i < base + spatial; i++) output[i] = sigmoid(raw[i]);
    }
  }
  const stride = anchors.length * spatial;
  for (const { start, end } of tree.groups) {
    const offset = 5 + start;
    if (temperature === 0) {
      // make_region_layer zero-initializes temperature; parse_region never
      // sets it. In blas.c even the largest term has exp(max/0 - max/0),
      // making the sum and every normalized output NaN.
      output.fill(NaN, offset, offset + (end - start) * stride);
    } else {
      for (let i = offset; i < offset + stride; i++) {
        softmax(raw, i, stride, end - start, output, i, stride);
      }
    }
  }
  return output;
}

// correct_region_boxes(relative=1): integer resize, then half the total
// padding (including half pixels for odd padding). Do not clip before NMS.
function letterbox(width: number, height: number) {
  if (![width, height].every(n => Number.isSafeInteger(n) && n > 0)) {
    throw new Error('Original width and height must be positive integers');
  }
  const w = Math.floor(net * width / Math.max(width, height));
  const h = Math.floor(net * height / Math.max(width, height));
  if (!w || !h) throw new Error('Letterbox resize has a zero dimension');
  return ({ x, y, w: bw, h: bh }: Box): Box => ({
    x: f((x - (net - w) / 2 / net) / f(w / net)),
    y: f((y - (net - h) / 2 / net) / f(h / net)),
    w: f(bw * f(net / w)),
    h: f(bh * f(net / h)),
  });
}

function overlap(a: number, aw: number, b: number, bw: number) {
  return Math.max(0, f(Math.min(f(a + aw / 2), f(b + bw / 2))
    - Math.max(f(a - aw / 2), f(b - bw / 2))));
}

function boxIou(a: Box, b: Box) {
  const intersection = f(overlap(a.x, a.w, b.x, b.w) * overlap(a.y, a.h, b.y, b.h));
  const union = f(f(f(a.w * a.h) + f(b.w * b.h)) - intersection);
  return union > 0 ? f(intersection / union) : 0;
}

// test_detector uses do_nms_sort, per class. A no-map box has one class.
export function nms(candidates: Detection[], threshold: number): Detection[] {
  const kept: Detection[] = [];
  for (const d of candidates.slice().sort((a, b) => b.score - a.score)) {
    if (!kept.some(k => k.classId === d.classId && boxIou(k.box, d.box) > f(threshold))) {
      kept.push(d);
    }
  }
  return kept;
}

export function decode(
  raw: Float32Array, tree: WordTree, names: string[],
  { width, height, mode = 'corrected', selection = 'darknet', obj = .25, hier = .5, iou = .45 }: Options,
) {
  if (mode !== 'corrected' && mode !== 'cpu' && mode !== 'cpu-temp1') throw new Error('Invalid mode');
  if (selection !== 'darknet' && selection !== 'conditional') throw new Error('Invalid selection');
  if (selection === 'conditional' && mode !== 'corrected') {
    throw new Error('Conditional selection requires corrected softmax');
  }
  if (![obj, hier, iou].every(n => n >= 0 && n <= 1)) throw new Error('Thresholds must be in [0, 1]');
  const correct = letterbox(width, height);
  const count = tree.parent.length;
  const anchorStride = (5 + count) * spatial;
  if (names.length !== count) throw new Error('Name count does not match tree');
  if (raw.length !== anchors.length * anchorStride) throw new Error('Wrong head length');
  for (let i = 0; i < raw.length; i++) {
    if (!Number.isFinite(raw[i])) throw new Error(`Non-finite raw head value at index ${i}`);
  }
  const cpu = mode === 'corrected' ? null : cpuRegion(raw, tree, mode === 'cpu' ? 0 : 1);
  const output = cpu ?? raw;
  const candidates: Detection[] = [];
  let invalidObjectness = 0;
  for (const [anchor, [aw, ah]] of anchors.entries()) {
    for (let cell = 0; cell < spatial; cell++) {
      const base = anchor * anchorStride + cell;
      const activated = (channel: number) => {
        const value = output[base + channel * spatial];
        return cpu ? value : sigmoid(value);
      };
      const score = activated(4);
      if (!Number.isFinite(score)) invalidObjectness++;
      if (!(score > f(obj))) continue;
      const row = Math.floor(cell / grid);
      const col = cell % grid;
      const box = correct({
        x: f(f(col + activated(0)) / grid),
        y: f(f(row + activated(1)) / grid),
        w: f(Math.exp(output[base + 2 * spatial]) * f(aw) / grid),
        h: f(Math.exp(output[base + 3 * spatial]) * f(ah) / grid),
      });
      if (!Object.values(box).every(Number.isFinite)) throw new Error(`Invalid box at index ${base}`);

      const offset = base + 5 * spatial;
      const values = cpu
        ? Float32Array.from({ length: count }, (_, i) => cpu[offset + i * spatial])
        : groupedSoftmax(tree, raw, offset, spatial);
      const conditional = selection === 'conditional' ? topPrediction(tree, values, hier) : null;
      propagate(tree, values);
      const classId = conditional ?? topPrediction(tree, values, hier);
      // get_region_detections(map=NULL) reports objectness alone as score.
      // In CPU diagnostic modes the class planes are not probabilities.
      candidates.push({
        anchor, row, col, classId, synset: tree.synsets[classId], name: names[classId],
        score, classProbability: cpu ? null : values[classId], box,
      });
    }
  }
  return {
    mode, selection, width, height, obj, hier, iou, invalidObjectness,
    beforeNms: candidates.length, detections: nms(candidates, iou),
  };
}
