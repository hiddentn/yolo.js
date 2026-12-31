"""Small synthetic Darknet files; no downloads or pretrained models required."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from tools.converter.convert import convert


REGION = "[region]\nnum=1\nclasses=1\ncoords=4\nsoftmax=1\n"
CONV = "[convolutional]\nfilters=6\nsize=1\nactivation=linear\n"


class ConvertTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.cfg = root / "test.cfg"
        self.weights = root / "test.weights"
        self.output = root / "test.onnx"

    def write(self, shape, layers, arrays=(), version=(0, 2)):
        _, c, h, w = shape
        self.cfg.write_text(
            f"[net]\nbatch=64\nchannels={c}\nheight={h}\nwidth={w}\n{layers}",
            encoding="utf-8",
        )
        with self.weights.open("wb") as f:
            f.write(struct.pack("<iii", *version, 0))
            f.write(struct.pack("<Q" if version == (0, 2) else "<I", 123))
            for array in arrays:
                np.asarray(array, dtype="<f4").tofile(f)

    def run_model(self, x, layers, arrays=(), version=(0, 2), cli=False, exact_bn=False):
        self.write(x.shape, layers, arrays, version)
        if cli:
            script = Path(__file__).resolve().parents[2] / "tools/converter/convert.py"
            flags = ["--exact-bn"] if exact_bn else []
            subprocess.run([sys.executable, script, self.cfg, self.weights, self.output, *flags], check=True)
        else:
            convert(self.cfg, self.weights, self.output, exact_bn)
        onnx.checker.check_model(str(self.output), full_check=True)
        # A standalone file must still run after moving away from the weights.
        self.weights.unlink()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(self.output), opts, providers=["CPUExecutionProvider"])
        image, = session.get_inputs()
        self.assertEqual((image.name, image.shape, image.type), ("images", list(x.shape), "tensor(float)"))
        for i, out in enumerate(session.get_outputs()):
            self.assertEqual((out.name, out.type), (f"head{i}", "tensor(float)"))
        return session.run(None, {"images": x})

    def test_strided_convolution_bn_and_leaky_relu(self):
        x = np.arange(-12, 12, dtype=np.float32).reshape(1, 1, 4, 6)
        filters = np.arange(-27, 27, dtype=np.float32).reshape(6, 1, 3, 3)
        bias = np.arange(6, dtype=np.float32)
        scale = bias - 2.5
        mean = bias + 1
        variance = np.array([0, 1e-12, 1e-6, 1, 4, 9], np.float32)
        layers = """
            [convolutional]
            size=3
            filters=6
            stride=2
            pad=1
            batch_normalize=1
            activation=leaky
        """ + REGION
        padded = np.pad(x[0, 0], 1)
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))[::2, ::2]
        conv = np.einsum("hwkl,ckl->hwc", patches, filters[:, 0])
        norm = ((conv - mean) / (np.sqrt(variance.astype(float)) + np.float32(1e-6))).astype(np.float32)
        y = norm * scale + bias
        expected = np.where(y > 0, y, y * 0.1)
        exact, = self.run_model(x, layers, [bias, scale, mean, variance, filters], exact_bn=True)
        np.testing.assert_allclose(exact[0].transpose(1, 2, 0), expected, rtol=2e-6)
        # The default folds normalization into one Conv; near-zero variances
        # amplify rounding, so compare relative to each channel's magnitude.
        folded, = self.run_model(x, layers, [bias, scale, mean, variance, filters], cli=True)
        scale_per_channel = np.abs(expected).max(axis=(0, 1)) + 1
        np.testing.assert_array_less(np.abs(folded[0].transpose(1, 2, 0) - expected) / scale_per_channel, 1e-5)

    def test_maxpool_asymmetric_padding_is_not_zero(self):
        x = -np.arange(1, 91, dtype=np.float32).reshape(1, 6, 3, 5)[..., ::-1, ::-1]
        layers = "[maxpool]\nsize=2\nstride=2\n[maxpool]\nsize=2\nstride=1\n" + REGION
        actual, = self.run_model(x, layers)
        # The first output column sees input columns 0..3, the others see 4.
        expected = x[..., -1:, [3, 4, 4]].repeat(2, axis=2)
        np.testing.assert_array_equal(actual, expected)

    def test_reorg_matches_blas_c_forward_zero(self):
        c, h, w, s = 8, 4, 6, 2
        x = np.arange(c * h * w, dtype=np.float32).reshape(1, c, h, w)
        actual, = self.run_model(x, "[reorg]\nstride=2\n[region]\nclasses=27\nnum=1")
        expected = []
        for k in range(c):
            offset, channel = divmod(k, c // (s * s))
            for j in range(h):
                for i in range(w):
                    y = j * s + offset // s
                    z = i * s + offset % s
                    expected.append(x.flat[z + w * s * (y + h * s * channel)])
        np.testing.assert_array_equal(actual, np.reshape(expected, (1, 32, 2, 3)))

    def test_local_dropout_and_connected(self):
        rng = np.random.default_rng(2026)
        x = rng.standard_normal((1, 2, 3, 4), dtype=np.float32)
        bias = rng.standard_normal((3, 3, 4), dtype=np.float32)
        matrices = rng.standard_normal((12, 3, 18), dtype=np.float32)
        fc_bias = rng.standard_normal(6, dtype=np.float32)
        fc = rng.standard_normal((6, 36), dtype=np.float32)
        layers = """
            [local]
            size=3
            pad=1
            stride=1
            filters=3
            activation=leaky
            [dropout]
            probability=.5
            [connected]
            output=6
            activation=linear
            [detection]
            classes=1
            num=1
            side=1
            coords=4
        """
        padded = np.pad(x[0], ((0, 0), (1, 1), (1, 1)))
        local = bias.copy()
        for j in range(3):
            for i in range(4):
                patch = padded[:, j:j+3, i:i+3].ravel()
                local[:, j, i] += matrices[j * 4 + i] @ patch
        expected = fc @ np.where(local < 0, 0.1 * local, local).ravel() + fc_bias
        for version, weights in [((0, 1), fc), ((1001, 0), fc.T)]:
            with self.subTest(version=version):
                actual, = self.run_model(x, layers, [bias, matrices, fc_bias, weights], version)
                np.testing.assert_allclose(actual, expected[None], rtol=1e-5, atol=1e-5)

    def test_v1_head_sizes_and_cli(self):
        x = np.array([[[[2.0, -3.0]]]], np.float32)
        for n, outputs in [(2, 1470), (3, 1715)]:
            with self.subTest(boxes=n):
                layers = f"""
                    [connected]
                    output={outputs}
                    activation=linear
                    [detection]
                    side=7
                    classes=20
                    num={n}
                    coords=4
                    sqrt=1
                """
                weights = np.arange(2 * outputs, dtype=np.float32).reshape(outputs, 2)
                actual, = self.run_model(x, layers, [np.ones(outputs), weights], cli=n == 2)
                np.testing.assert_array_equal(actual, (weights @ x.ravel() + 1)[None])

    def test_v3_order_shortcut_routes_and_upsample(self):
        x = np.arange(-72, 72, dtype=np.float32).reshape(1, 6, 4, 6)
        layers = CONV + """
            [maxpool]
            stride=2
            size=2
            [shortcut]
            from=-1
            activation=linear
            [yolo]
            num=3
            mask=2
            classes=1
            [route]
            layers=-3
            [upsample]
            stride=2
            [route]
            layers=-1, 0
            [yolo]
            num=3
            mask=0, 1
            classes=1
            [route]
            layers=0
            [yolo]
            num=3
            mask=1
            classes=1
        """
        heads = self.run_model(x, layers, [np.ones(6), np.eye(6)])
        pooled = x[..., 1::2, 1::2] + 1
        upsampled = pooled.repeat(2, axis=2).repeat(2, axis=3)
        self.assertEqual(len(heads), 3)
        np.testing.assert_array_equal(heads[0], pooled * 2)
        np.testing.assert_array_equal(heads[1], np.concatenate([upsampled, x + 1], axis=1))
        np.testing.assert_array_equal(heads[2], x + 1)

    def test_yolo9000_keeps_tree_logits(self):
        x = np.ones((1, 1, 1, 1), np.float32)
        layers = "batch=64\n" + CONV.replace("filters=6", "filters=28269") + """
            [region]
            classes=9418
            coords=4
            num=3
            tree=data/9k.tree
            map=data/coco9k.map
            softmax=1
        """
        w = np.arange(28269, dtype=np.float32)
        actual, = self.run_model(x, layers, [w, w])
        np.testing.assert_array_equal(actual, (2 * w).reshape(1, -1, 1, 1))

    def test_bad_weights_preserve_previous_model(self):
        self.write((1, 1, 1, 1), CONV + REGION, [np.zeros(12)])
        data = self.weights.read_bytes()
        self.output.write_bytes(b"previous")
        for contents, error in [
            (data[:8], "header"), (data[:18], "seen"), (data[:-1], "truncated"),
            (data + b"x", "trailing"), (data[:-4] + struct.pack("<f", np.nan), "non-finite"),
        ]:
            with self.subTest(error=error):
                self.weights.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, error):
                    convert(self.cfg, self.weights, self.output)
                self.assertEqual(self.output.read_bytes(), b"previous")
                self.assertEqual(len(list(self.output.parent.iterdir())), 3)

    def test_bad_cfg(self):
        for layers, error in [
            ("[foo]", "unsupported layer"),
            ("[dropout]", "must end"),
            ("[route]\nlayers=-1", "invalid source"),
            ("[reorg]\nstride=2", "incompatible"),
            ("[maxpool]\nstride=0", "positive"),
            ("[yolo]\nnum=1\nclasses=1\nmask=1", "invalid yolo mask"),
            ("[region]\nnum=2\nclasses=1", "expected head shape"),
            ("[convolutional]\nfilters=1\nbinary=1", "unsupported options"),
            ("width=123", "conflicting"),
        ]:
            with self.subTest(layers=layers):
                self.write((1, 6, 4, 4), layers)
                with self.assertRaisesRegex(ValueError, error):
                    convert(self.cfg, self.weights, self.output)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
