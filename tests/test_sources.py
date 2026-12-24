import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from quadmimic import sources


class SourceTests(unittest.TestCase):
    def test_transient_failure_then_success(self):
        failure = HTTPError("https://example.com", 503, "offline", {}, None)
        with (
            patch.object(sources, "sleep") as delay,
            patch.object(
                sources, "urlopen", side_effect=[failure, io.BytesIO(b"mesh")]
            ) as op,
        ):
            self.assertEqual(sources.download("https://example.com"), b"mesh")
        self.assertEqual(op.call_count, 2)
        delay.assert_called_once_with(1)

    def test_missing_asset_does_not_retry(self):
        missing = HTTPError("https://example.com", 404, "missing", {}, None)
        with patch.object(sources, "urlopen", side_effect=missing) as op:
            with self.assertRaises(HTTPError):
                sources.download("https://example.com")
        op.assert_called_once()

    def test_deduplicate_by_digest_and_never_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sources, "ROOT", Path(tmp)),
        ):
            config = sources.ROOT / "configs"
            config.mkdir()
            digest = hashlib.sha256(b"mesh").hexdigest()
            (config / "demo.sha256").write_text(
                f"{digest}  go2/left.stl\n{digest}  go2/right.stl\n"
            )
            with patch.object(sources, "download", return_value=b"wrong"):
                with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                    sources.ensure_inputs(True)
            with patch.object(sources, "download", return_value=b"mesh") as get:
                sources.ensure_inputs(True)
                sources.ensure_inputs(False)
            get.assert_called_once()
            right = sources.ROOT / "assets/source/go2/right.stl"
            self.assertEqual(right.read_bytes(), b"mesh")
            right.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                sources.ensure_inputs(True)
            self.assertEqual(right.read_bytes(), b"other")
