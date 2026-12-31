import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "validation"))
import checkpoints
import validate


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.cache = Path(cache.name)
        self.spec = {
            "url": "https://example.org/fixture",
            "bytes": 4,
            "sha256": hashlib.sha256(b"test").hexdigest(),
        }
        self.enterContext(patch.dict(checkpoints.MODELS, {"test": self.spec}))

    def fetch(self, content, span):
        response = io.BytesIO(content)
        response.status = 206
        response.headers = {"Content-Range": span}
        with patch.object(checkpoints, "urlopen", return_value=response):
            return checkpoints.checkpoint(self.cache, "test", fetch=True)

    def test_cached_file_is_verified_every_time(self):
        path = self.fetch(b"test", "bytes 0-3/4")
        self.assertEqual(path.read_bytes(), b"test")
        path.write_bytes(b"abcd")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            checkpoints.checkpoint(self.cache, "test")

    def test_reject_wrong_range_and_digest_before_publish(self):
        for content, span in [(b"test", "bytes 1-4/5"), (b"abcd", "bytes 0-3/4")]:
            with self.assertRaises(ValueError):
                self.fetch(content, span)
            self.assertEqual(list(self.cache.iterdir()), [])

    def test_missing_does_not_download_by_default(self):
        with self.assertRaises(FileNotFoundError):
            checkpoints.checkpoint(self.cache, "test")

    def test_interrupted_transfer_resumes_at_correct_offset(self):
        first = io.BytesIO(b"te")
        first.status = 200
        rest = io.BytesIO(b"st")
        rest.status = 206
        rest.headers = {"Content-Range": "bytes 2-3/4"}
        with patch.object(checkpoints, "urlopen", side_effect=[first, rest]) as get:
            with patch.object(checkpoints.time, "sleep"):
                path = checkpoints.checkpoint(self.cache, "test", fetch=True)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=2-3")
        self.assertEqual(path.read_bytes(), b"test")

    def test_split_parts_are_joined_and_verified_together(self):
        self.spec["parts"] = [{"url": self.spec["url"] + part, "bytes": 2} for part in ("a", "b")]
        first, second = io.BytesIO(b"te"), io.BytesIO(b"st")
        first.status = second.status = 200
        with patch.object(checkpoints, "urlopen", side_effect=[first, second]):
            path = checkpoints.checkpoint(self.cache, "test", fetch=True)
        self.assertEqual(path.read_bytes(), b"test")


class ParityTests(unittest.TestCase):
    def test_comparison_includes_every_logit(self):
        expected = np.zeros((1, 255, 13, 13), dtype=np.float32)
        actual = expected.copy()
        actual[0, -1, -1, -1] = 0.01
        self.assertFalse(validate.compare(expected, actual)["passed"])
        self.assertTrue(validate.compare(expected, expected)["passed"])

    def test_reject_malformed_outputs(self):
        expected = np.zeros((2, 3), dtype=np.float32)
        for actual in [expected.T, expected.astype(np.float64), expected + np.nan]:
            with self.assertRaises(ValueError):
                validate.compare(expected, actual)


if __name__ == "__main__":
    unittest.main()
