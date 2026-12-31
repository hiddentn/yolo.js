"""Convert the original Darknet YOLO v1/v2/v3 and YOLO9000 inference graphs."""

import argparse
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def read_cfg(path):
    """Keep repeated sections in order: Darknet references layers by index."""
    sections = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].partition(";")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            options = {}
            sections.append((line[1:-1].strip(), options))
            continue
        key, _, value = map(str.strip, line.partition("="))
        if not sections or not key or not value:
            raise ValueError(f"{path}:{number}: expected [section] or key=value")
        # yolo9000.cfg repeats identical batch and subdivisions options.
        if options.setdefault(key, value) != value:
            raise ValueError(f"{path}:{number}: conflicting values for {key}")
    if not sections or sections[0][0] not in ("net", "network"):
        raise ValueError("cfg must start with [net]")
    return sections[0][1], sections[1:]


def positive(options, key, default=None):
    if default is None and key not in options:
        raise ValueError(f"missing {key}")
    value = int(options.get(key, default))
    if value <= 0:
        raise ValueError(f"{key} must be positive")
    return value


def varint(n):
    """Protobuf unsigned integer encoding for field tags and lengths."""
    data = bytearray()
    while n >= 128:
        data.append((n & 127) | 128)
        n >>= 7
    data.append(n)
    return bytes(data)


def field_header(number, size):
    return varint((number << 3) | 2) + varint(size)


class Weights:
    """Read small arrays now and stream large kernels directly into the ONNX file."""

    def __init__(self, source):
        self.source = source
        self.end = os.fstat(source.fileno()).st_size
        self.kernels = []
        header = source.read(12)
        if len(header) != 12:
            raise ValueError("truncated weights header")
        major, minor, _ = struct.unpack("<iii", header)
        self.transpose = major > 1000 or minor > 1000
        seen = 8 if major * 10 + minor >= 2 and max(major, minor) < 1000 else 4
        if len(source.read(seen)) != seen:
            raise ValueError("truncated weights header (seen)")

    def array(self, *shape):
        count = math.prod(shape)
        if count * 4 > self.end - self.source.tell():
            raise ValueError(f"truncated weights: expected {count} floats")
        data = np.fromfile(self.source, dtype="<f4", count=count)
        if not np.isfinite(data).all():
            raise ValueError("non-finite weights")
        return data.reshape(shape)

    def kernel(self, name, *shape):
        offset = self.source.tell()
        size = math.prod(shape) * 4
        if offset + size > self.end:
            raise ValueError(f"truncated weights: expected {size} bytes at offset {offset}")
        self.source.seek(size, os.SEEK_CUR)
        self.kernels.append((name, shape, offset, size))
        return name

    def write(self, graph, output):
        extra = self.end - self.source.tell()
        if extra:
            raise ValueError(f"{extra} trailing bytes in weights; check cfg and weights match")

        # YOLOv1's local kernel alone is 441 MiB. Serialize the small protobufs
        # normally, framing only the nested length-delimited fields ourselves
        # so raw_data never needs to exist as a model-sized Python bytes object.
        model = onnx.ModelProto(ir_version=8, producer_name="darknet-yolo")
        model.opset_import.add(domain="", version=13)
        output.write(model.SerializeToString())
        kernels = []
        for name, shape, offset, size in self.kernels:
            tensor = TensorProto(name=name, dims=shape, data_type=TensorProto.FLOAT)
            prefix = tensor.SerializeToString() + field_header(TensorProto.RAW_DATA_FIELD_NUMBER, size)
            field = field_header(graph.INITIALIZER_FIELD_NUMBER, len(prefix) + size)
            kernels.append((field + prefix, offset, size, name))
        length = graph.ByteSize() + sum(len(p) + n for p, _, n, _ in kernels)
        output.write(field_header(model.GRAPH_FIELD_NUMBER, length))
        output.write(graph.SerializeToString())
        for prefix, offset, remaining, name in kernels:
            output.write(prefix)
            self.source.seek(offset)
            while remaining:
                size = min(remaining, 4 * 1024 * 1024)
                block = self.source.read(size)
                if len(block) != size:
                    raise ValueError(f"truncated weights in {name}")
                if not np.isfinite(np.frombuffer(block, dtype="<f4")).all():
                    raise ValueError(f"non-finite weights in {name}")
                output.write(block)
                remaining -= size


class Tensor(NamedTuple):
    name: str
    shape: tuple

    def info(self):
        return helper.make_tensor_value_info(self.name, TensorProto.FLOAT, self.shape)


def spatial(h, w, size, stride, total_pad):
    if total_pad < 0 or min(h, w) + total_pad < size:
        raise ValueError("invalid padding or kernel larger than padded input")
    return (h + total_pad - size) // stride + 1, (w + total_pad - size) // stride + 1


def check_head(kind, options, shape):
    count = positive(options, "num", 1)
    classes = positive(options, "classes")
    if kind == "detection":
        coords = positive(options, "coords", 1)
        cells = positive(options, "side", 7) ** 2
        expected = (1, cells * (classes + count * (coords + 1)))
    else:
        if len(shape) != 4:
            raise ValueError("expected NCHW head")
        coords = positive(options, "coords", 4) if kind == "region" else 4
        if kind == "yolo" and "mask" in options:
            mask = [int(i) for i in options["mask"].split(",")]
            if min(mask) < 0 or max(mask) >= count or len(set(mask)) != len(mask):
                raise ValueError("invalid yolo mask")
            count = len(mask)
        expected = (1, count * (classes + coords + 1), *shape[2:])
    if shape != expected:
        raise ValueError(f"expected head shape {expected}, got {shape}")


class Converter:
    def __init__(self, weights, exact_bn=False):
        self.weights = weights
        self.exact_bn = exact_bn
        self.layers = []
        self.graph = onnx.GraphProto(name="Darknet YOLO")

    def const(self, value):
        name = f"const{len(self.graph.initializer)}"
        self.graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *inputs, **attrs):
        name = f"layer{len(self.layers)}_{kind}_{len(self.graph.node)}"
        self.graph.node.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def reshape(self, x, *shape):
        return self.op("Reshape", x, self.const(np.array(shape, dtype=np.int64)))

    def activate(self, x, activation):
        if activation == "linear":
            return x
        if activation == "leaky":
            return self.op("LeakyRelu", x, alpha=0.1)
        if activation == "logistic":
            return self.op("Sigmoid", x)
        raise ValueError(f"unsupported activation: {activation}")

    def convolution(self, x, options):
        _, c, h, w = x.shape
        n = positive(options, "filters")
        k = positive(options, "size", 1)
        s = positive(options, "stride", 1)
        pad = k // 2 if int(options.get("pad", 0)) else int(options.get("padding", 0))
        oh, ow = spatial(h, w, k, s, 2 * pad)
        bias = self.weights.array(n)
        bn = int(options.get("batch_normalize", 0))
        if bn:
            scale, mean, variance = self.weights.array(3, n, 1, 1)
            if np.any(variance < 0):
                raise ValueError("negative batch normalization variance")
            # blas.c normalize_cpu uses sqrt(double) + 1e-6f, with epsilon outside sqrt.
            denom = (np.sqrt(variance.astype(np.float64)) + np.float32(1e-6)).astype(np.float32)
        attrs = dict(pads=[pad] * 4, strides=[s, s], kernel_shape=[k, k])
        if bn and not self.exact_bn:
            # Fold into the kernel and bias in float64: one Conv runs faster on every
            # provider. Raw heads stay within 3e-4 of Darknet on the pinned models.
            factor = scale.reshape(n).astype(np.float64) / denom.reshape(n)
            kernel = self.weights.array(n, c, k, k).astype(np.float64) * factor[:, None, None, None]
            shift = bias.astype(np.float64) - mean.reshape(n) * factor
            y = self.op("Conv", x.name, self.const(kernel.astype(np.float32)), self.const(shift.astype(np.float32)), **attrs)
            return Tensor(self.activate(y, options.get("activation", "logistic")), (1, n, oh, ow))
        kernel = self.weights.kernel(f"kernel{len(self.layers)}", n, c, k, k)
        inputs = [x.name, kernel]
        if not bn:
            inputs.append(self.const(bias))
        y = self.op("Conv", *inputs, **attrs)
        if bn:
            # Preserve the order of Darknet's four FP32 operations.
            y = self.op("Sub", y, self.const(mean))
            y = self.op("Div", y, self.const(denom))
            y = self.op("Mul", y, self.const(scale))
            y = self.op("Add", y, self.const(bias[:, None, None]))
        return Tensor(self.activate(y, options.get("activation", "logistic")), (1, n, oh, ow))

    def local(self, x, options):
        _, c, h, w = x.shape
        n = positive(options, "filters")
        k = positive(options, "size", 1)
        s = positive(options, "stride", 1)
        p = int(options.get("pad", 0))
        if p and 2 * p != k - 1:
            raise ValueError("local padding must agree with Darknet's im2col dimensions")
        oh, ow = spatial(h, w, k, s, 2 * p)
        shape = (1, n, oh, ow)
        bias = self.weights.array(*shape)
        kernel = self.weights.kernel(f"kernel{len(self.layers)}", oh * ow, n, c * k * k)

        # im2col in (location, channel, kernel row, kernel column) order.
        # Share spatial gather indices across channels and keep the original
        # location-major weights as the left operand of batched MatMul.
        y = x.name
        if p:
            y = self.op("Pad", y, self.const(np.array([0, 0, p, p] * 2, np.int64)))
        row = w + 2 * p
        starts = (np.arange(oh)[:, None] * row + np.arange(ow)).reshape(-1, 1) * s
        offsets = (np.arange(k)[:, None] * row + np.arange(k)).reshape(1, -1)
        y = self.op("Gather", self.reshape(y, c, -1), self.const(starts + offsets), axis=1)
        y = self.op("Transpose", y, perm=[1, 0, 2])
        y = self.op("MatMul", kernel, self.reshape(y, oh * ow, c * k * k, 1))
        y = self.op("Transpose", y, perm=[2, 1, 0])
        y = self.op("Add", self.reshape(y, *shape), self.const(bias))
        return Tensor(self.activate(y, options.get("activation", "logistic")), shape)

    def connected(self, x, options):
        n = positive(options, "output")
        bias = self.weights.array(n)
        dims = (n, math.prod(x.shape))
        if self.weights.transpose:
            dims = dims[::-1]
        kernel = self.weights.kernel(f"kernel{len(self.layers)}", *dims)
        y = self.op("Gemm", self.op("Flatten", x.name), kernel, self.const(bias),
                    transB=int(not self.weights.transpose))
        return Tensor(self.activate(y, options.get("activation", "logistic")), (1, n))

    def reference(self, index):
        if not -len(self.layers) <= index < len(self.layers) or self.layers[index] is None:
            raise ValueError(f"invalid source layer {index}")
        return self.layers[index]

    def layer(self, kind, options, x):
        if kind == "route":
            parts = [self.reference(int(i)) for i in options["layers"].split(",")]
            if len(parts) == 1:
                return parts[0]
            _, _, h, w = parts[0].shape
            if any(t.shape[2:] != (h, w) for t in parts):
                raise ValueError("mismatched route dimensions")
            y = self.op("Concat", *(t.name for t in parts), axis=1)
            return Tensor(y, (1, sum(t.shape[1] for t in parts), h, w))
        if x is None:
            raise ValueError("only a route may follow a detection head")
        if kind in ("detection", "region", "yolo"):
            check_head(kind, options, x.shape)
            head = Tensor(f"head{len(self.graph.output)}", x.shape)
            self.graph.node.append(helper.make_node("Identity", [x.name], [head.name], name=head.name))
            self.graph.output.append(head.info())
            return None  # Preserve the layer index; decoded tensors are unavailable.
        if kind == "convolutional":
            return self.convolution(x, options)
        if kind == "local":
            return self.local(x, options)
        if kind == "connected":
            return self.connected(x, options)
        if kind == "dropout":
            return x
        if kind == "shortcut":
            other = self.reference(int(options["from"]))
            if x.shape != other.shape:
                raise ValueError("mismatched shortcut dimensions")
            y = self.op("Add", x.name, other.name)
            return Tensor(self.activate(y, options.get("activation", "linear")), x.shape)
        _, c, h, w = x.shape
        s = positive(options, "stride", 2 if kind == "upsample" else 1)
        if kind == "maxpool":
            k = positive(options, "size", s)
            pad = int(options.get("padding", k - 1))
            oh, ow = spatial(h, w, k, s, pad)
            # Darknet specifies total padding, with odd pixels at bottom/right.
            pads = [pad // 2] * 2 + [pad - pad // 2] * 2
            y = self.op("MaxPool", x.name, kernel_shape=[k, k], strides=[s, s], pads=pads)
            return Tensor(y, (1, c, oh, ow))
        if kind == "upsample":
            scales = self.const(np.array([1, 1, s, s], np.float32))
            y = self.op("Resize", x.name, "", scales, mode="nearest",
                        coordinate_transformation_mode="asymmetric", nearest_mode="floor")
            return Tensor(y, (1, c, h * s, w * s))
        if kind == "reorg":
            if h % s or w % s or c % (s * s):
                raise ValueError("incompatible reorg dimensions")
            # reorg_layer.c passes *input* w,h,c to reorg_cpu(forward=0).
            # It reads the buffer as C/s² x H*s x W*s before permuting.
            y = self.reshape(x.name, 1, c // (s * s), h, s, w, s)
            y = self.op("Transpose", y, perm=[0, 3, 5, 1, 2, 4])
            shape = (1, c * s * s, h // s, w // s)
            return Tensor(self.reshape(y, *shape), shape)
        raise ValueError(f"unsupported layer [{kind}]")

    def build(self, net, sections):
        shape = (1, *(positive(net, k) for k in ("channels", "height", "width")))
        x = Tensor("images", shape)
        self.graph.input.append(x.info())
        allowed = {
            "convolutional": "filters size stride pad padding batch_normalize activation",
            "local": "filters size stride pad activation",
            "connected": "output activation",
            "dropout": "probability",
            "shortcut": "from activation",
            "route": "layers",
            "maxpool": "stride size padding",
            "upsample": "stride",
            "reorg": "stride",
        }
        for index, (kind, options) in enumerate(sections):
            try:
                if kind in allowed:
                    unknown = options.keys() - allowed[kind].split()
                    if unknown:
                        raise ValueError(f"unsupported options: {', '.join(sorted(unknown))}")
                x = self.layer(kind, options, x)
                self.layers.append(x)
            except (ValueError, KeyError) as exc:
                raise ValueError(f"layer {index} [{kind}]: {exc}") from exc
        if not self.graph.output or x is not None:
            raise ValueError("cfg must end in [detection], [region] or [yolo]")
        return self.graph


def convert(cfg, weights, output, exact_bn=False):
    cfg, weights, output = map(Path, (cfg, weights, output))
    if output.resolve() in (cfg.resolve(), weights.resolve()):
        raise ValueError("output must differ from cfg and weights")
    net, sections = read_cfg(cfg)
    with weights.open("rb") as source:
        reader = Weights(source)
        graph = Converter(reader, exact_bn).build(net, sections)
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=output.parent, suffix=".onnx", delete=False)
        temporary = Path(tmp.name)
        try:
            with tmp:
                reader.write(graph, tmp)
            onnx.checker.check_model(str(temporary))
            temporary.chmod(0o644)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cfg", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path, help="single-file ONNX model with raw detection heads")
    parser.add_argument("--exact-bn", action="store_true",
                        help="keep Darknet's unfolded batch normalization (slower, bit-closer)")
    args = parser.parse_args()
    try:
        convert(args.cfg, args.weights, args.output, args.exact_bn)
    except (OSError, ValueError, onnx.checker.ValidationError) as exc:
        parser.error(str(exc))
