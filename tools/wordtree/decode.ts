import { readFileSync } from 'node:fs';
import { endianness } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { classes, decode, headFloats, type Options } from './decoder.ts';
import { parseTree } from './wordtree.ts';

const usage = `node --experimental-strip-types tools/wordtree/decode.ts \\
  --head head0.bin --darknet DIR --width W --height H \\
  [--mode corrected|cpu|cpu-temp1] [--selection darknet|conditional] \\
  [--obj 0.25] [--hier 0.5] [--iou 0.45]`;

function main() {
  const { values } = parseArgs({
    options: {
      head: { type: 'string' }, darknet: { type: 'string' },
      width: { type: 'string' }, height: { type: 'string' },
      mode: { type: 'string' }, selection: { type: 'string' },
      obj: { type: 'string' }, hier: { type: 'string' }, iou: { type: 'string' },
      help: { type: 'boolean' },
    },
  });
  if (values.help) return console.log(usage);
  const { head, darknet, width, height } = values;
  if (!head || !darknet || !width || !height) throw new Error(usage);
  const data = (ext: string) => readFileSync(join(darknet, 'data', `9k.${ext}`), 'utf8');
  const tree = parseTree(data('tree'));
  const labels = data('labels').trimEnd().split(/\r?\n/);
  const names = data('names').trimEnd().split(/\r?\n/);
  if (tree.parent.length !== classes || labels.length !== classes ||
      labels.some((id, i) => id !== tree.synsets[i])) {
    throw new Error(`Expected ${classes} matching tree and label rows`);
  }
  if (names.length !== classes || names.some(name => !name.trim())) {
    throw new Error(`Expected ${classes} nonempty names`);
  }
  const bytes = readFileSync(head);
  if (bytes.byteLength !== headFloats * 4) {
    throw new Error(`Expected ${headFloats * 4} bytes of little-endian float32; got ${bytes.byteLength}`);
  }
  if (endianness() === 'BE') bytes.swap32();
  const raw = new Float32Array(bytes.buffer, bytes.byteOffset, headFloats);
  const result = decode(raw, tree, names, {
    width: Number(width), height: Number(height),
    mode: values.mode as Options['mode'], selection: values.selection as Options['selection'],
    obj: values.obj === undefined ? undefined : Number(values.obj),
    hier: values.hier === undefined ? undefined : Number(values.hier),
    iou: values.iou === undefined ? undefined : Number(values.iou),
  });
  console.log(JSON.stringify(result, null, 2));
}

try {
  main();
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
}
