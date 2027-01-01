"""Download and verify the original chronological Bank Marketing data from UCI."""
import hashlib
import io
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
# SHA-256 of the unmodified bank-full.csv extracted from UCI's public ZIP.
EXPECTED_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"


def verify(csv):
    if hashlib.sha256(csv).hexdigest() != EXPECTED_SHA256:
        raise ValueError(
            "Unexpected bank-full.csv checksum. Use the original, unmodified UCI CSV."
        )


def download():
    target = ROOT / "data" / "bank-full.csv"
    if target.exists():
        try:
            verify(target.read_bytes())
        except ValueError as error:
            raise ValueError(
                f"{target} does not match the original UCI dataset. "
                "Move the existing file aside and rerun download_data.py to retrieve a clean copy."
            ) from error
        print(f"Already available and verified: {target}")
        return target

    with urllib.request.urlopen(URL, timeout=60) as response:
        raw = response.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        names = outer.namelist()
        if "bank-full.csv" in names:
            csv = outer.read("bank-full.csv")
        else:
            with zipfile.ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
                csv = inner.read("bank-full.csv")
    verify(csv)

    # Write a unique temporary sibling, then rename it only after a complete write.
    # Keeping it on the same filesystem makes the replacement atomic.
    target.parent.mkdir(exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(csv)
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

    print(f"Downloaded and verified {target} ({len(csv):,} bytes)")
    return target


if __name__ == "__main__":
    download()
