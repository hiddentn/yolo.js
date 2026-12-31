/**
 * Original Darknet networks that the converter and detector support and validate.
 * `graphBytes` is the size of the ONNX graph that `pnpm model:prepare` builds.
 */
export const models = {
  'yolov3-tiny': { title: 'Tiny YOLOv3', family: 'YOLOv3', head: 'yolo', dataset: 'COCO', classes: 80, input: 416, weightsBytes: 35_434_956, graphBytes: 35_401_441 },
  yolov3: { title: 'YOLOv3', family: 'YOLOv3', head: 'yolo', dataset: 'COCO', classes: 80, input: 608, weightsBytes: 248_007_048, graphBytes: 247_715_184 },
  'yolov2-tiny': { title: 'Tiny YOLOv2', family: 'YOLOv2', head: 'region', dataset: 'COCO', classes: 80, input: 416, weightsBytes: 44_948_600, graphBytes: 44_921_335 },
  yolov2: { title: 'YOLOv2', family: 'YOLOv2', head: 'region', dataset: 'COCO', classes: 80, input: 608, weightsBytes: 203_934_260, graphBytes: 203_817_814 },
  yolo9000: { title: 'YOLO9000', family: 'YOLOv2', head: 'tree', dataset: 'ImageNet + COCO WordTree', classes: 9418, input: 544, weightsBytes: 195_230_020, graphBytes: 195_149_599 },
  'yolov1-tiny': { title: 'Tiny YOLOv1', family: 'YOLOv1', head: 'detection', dataset: 'VOC', classes: 20, input: 448, weightsBytes: 108_399_816, graphBytes: 108_375_642 },
  yolov1: { title: 'YOLOv1', family: 'YOLOv1', head: 'detection', dataset: 'VOC', classes: 20, input: 448, weightsBytes: 789_312_988, graphBytes: 789_166_989 },
} as const

export type ModelName = keyof typeof models
