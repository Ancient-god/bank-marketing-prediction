"""Download the original chronological Bank Marketing data from UCI."""
import io
import urllib.request
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
def download():
    target = ROOT / "data" / "bank-full.csv"
    if target.exists():
        print(f"Already available: {target}")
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
    if not csv.startswith(b'"age";"job";'):
        raise ValueError("Unexpected CSV format; verify UCI dataset.")
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(csv)
    print(f"Downloaded {target} ({len(csv):,} bytes)")
    return target
if __name__ == "__main__":
    download()
