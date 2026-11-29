import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))


def headers(name: str) -> dict:
    with gzip.open(FIXTURES / f"{name}.headers.json.gz", "rt", encoding="utf-8") as f:
        out = json.load(f)
    out.pop("__metadata__", None)
    return out


def metadata(name: str) -> dict | None:
    with gzip.open(FIXTURES / f"{name}.headers.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f).get("__metadata__")
