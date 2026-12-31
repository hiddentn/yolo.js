import type { ModelManifest } from '../../packages/yolo/src/core/manifest.js'

// pjreddie/darknet data/coco.names and data/voc.names, in channel order.
export const coco =
  'person,bicycle,car,motorbike,aeroplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,sofa,pottedplant,bed,diningtable,toilet,tvmonitor,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(
    ',',
  )
export const voc = 'aeroplane,bicycle,bird,boat,bottle,bus,car,cat,chair,cow,diningtable,dog,horse,motorbike,person,pottedplant,sheep,sofa,train,tvmonitor'.split(',')

const common = { format: 'yolo.js/model', version: 2, sha256: 'a'.repeat(64), bytes: 4 } as const

export function tinyV3(): ModelManifest {
  return {
    ...common,
    name: 'yolov3-tiny',
    title: 'Tiny YOLOv3',
    file: 'yolov3-tiny.onnx',
    input: { name: 'images', width: 416, height: 416, layout: 'NCHW', color: 'RGB', resize: 'letterbox' },
    labels: coco,
    outputs: [
      { name: 'head0', shape: [1, 255, 13, 13] },
      { name: 'head1', shape: [1, 255, 26, 26] },
    ],
    head: {
      type: 'yolo',
      anchors: [
        [10, 14],
        [23, 27],
        [37, 58],
        [81, 82],
        [135, 169],
        [344, 319],
      ],
      masks: [
        [3, 4, 5],
        [0, 1, 2],
      ],
    },
  }
}

export function tinyV2(): ModelManifest {
  return {
    ...common,
    name: 'yolov2-tiny',
    title: 'Tiny YOLOv2',
    file: 'yolov2-tiny.onnx',
    input: { name: 'images', width: 416, height: 416, layout: 'NCHW', color: 'RGB', resize: 'letterbox' },
    labels: coco,
    outputs: [{ name: 'head0', shape: [1, 425, 13, 13] }],
    head: {
      type: 'region',
      anchors: [
        [0.57273, 0.677385],
        [1.87446, 2.06253],
        [3.33843, 5.47434],
        [7.88282, 3.52778],
        [9.77052, 9.16828],
      ],
    },
  }
}

/** A five-node tree: roots a, b; c, d under a; e under c. */
export function smallTree(): ModelManifest {
  return {
    ...common,
    name: 'tree',
    title: 'Tree',
    file: 'tree.onnx',
    input: { name: 'images', width: 544, height: 544, layout: 'NCHW', color: 'RGB', resize: 'letterbox' },
    labels: ['A', 'B', 'C', 'D', 'E'],
    outputs: [{ name: 'head0', shape: [1, 30, 17, 17] }],
    head: {
      type: 'tree',
      anchors: [
        [0.77871, 1.14074],
        [3.00525, 4.31277],
        [9.22725, 9.61974],
      ],
      parents: [-1, -1, 0, 0, 2],
      synsets: ['a', 'b', 'c', 'd', 'e'],
    },
  }
}

export function tinyV1(boxes = 2): ModelManifest {
  return {
    ...common,
    name: 'yolov1-tiny',
    title: 'Tiny YOLOv1',
    file: 'yolov1-tiny.onnx',
    input: { name: 'images', width: 448, height: 448, layout: 'NCHW', color: 'RGB', resize: 'stretch' },
    labels: voc,
    outputs: [{ name: 'head0', shape: [1, 49 * (20 + 5 * boxes)] }],
    head: { type: 'detection', side: 7, boxes, sqrt: true, softmax: false },
  }
}

export const options = { confidence: 0.25, iouThreshold: 0.45, maxDetections: 100, hierarchyThreshold: 0.5 }

export function transform(width: number, height: number, net = 416, resize: 'letterbox' | 'stretch' = 'letterbox') {
  let resizedWidth = net
  let resizedHeight = net
  if (resize === 'letterbox') {
    if (Math.fround(net / width) < Math.fround(net / height)) resizedHeight = Math.floor((height * net) / width)
    else resizedWidth = Math.floor((width * net) / height)
  }
  return { width, height, netWidth: net, netHeight: net, resizedWidth, resizedHeight }
}
