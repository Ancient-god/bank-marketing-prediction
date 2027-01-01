"""Dataset-fetch regression tests using small fake archives, not the real dataset."""
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import download_data


def archive(name, content):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as zipped:
        zipped.writestr(name, content)
    return output.getvalue()


class TestDownloadData(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.target = self.root / "data" / "bank-full.csv"
        self.content = b"fake original dataset\n"
        root_patch = patch.object(download_data, "ROOT", self.root)
        checksum_patch = patch.object(
            download_data, "EXPECTED_SHA256", hashlib.sha256(self.content).hexdigest()
        )
        root_patch.start()
        checksum_patch.start()
        self.addCleanup(root_patch.stop)
        self.addCleanup(checksum_patch.stop)

    def test_direct_archive(self):
        with patch.object(
            download_data.urllib.request, "urlopen",
            return_value=io.BytesIO(archive("bank-full.csv", self.content))
        ):
            self.assertEqual(download_data.download(), self.target)
        self.assertEqual(self.target.read_bytes(), self.content)

    def test_nested_archive(self):
        raw = archive("bank.zip", archive("bank-full.csv", self.content))
        with patch.object(
            download_data.urllib.request, "urlopen", return_value=io.BytesIO(raw)
        ):
            download_data.download()
        self.assertEqual(self.target.read_bytes(), self.content)

    def test_existing_verified_file_does_not_download_again(self):
        self.target.parent.mkdir()
        self.target.write_bytes(self.content)
        with patch.object(download_data.urllib.request, "urlopen") as request:
            self.assertEqual(download_data.download(), self.target)
            request.assert_not_called()

    def test_existing_invalid_file_is_not_overwritten(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"local edited file")
        with patch.object(download_data.urllib.request, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "Move the existing file aside"):
                download_data.download()
            request.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"local edited file")

    def test_wrong_payload_is_rejected_before_writing(self):
        raw = archive("bank-full.csv", b"unexpected content")
        with patch.object(
            download_data.urllib.request, "urlopen", return_value=io.BytesIO(raw)
        ):
            with self.assertRaisesRegex(ValueError, "checksum"):
                download_data.download()
        self.assertFalse(self.target.exists())

    def test_failed_atomic_replace_leaves_no_partial_file(self):
        raw = archive("bank-full.csv", self.content)
        with patch.object(
            download_data.urllib.request, "urlopen", return_value=io.BytesIO(raw)
        ), patch.object(Path, "replace", side_effect=OSError("simulated write failure")):
            with self.assertRaises(OSError):
                download_data.download()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.target.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
