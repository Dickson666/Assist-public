"""Install the spaCy model that misaki's English G2P requires.

Why this exists: `misaki.en.G2P.__init__` does

    name = f"en_core_web_{'trf' if trf else 'sm'}"
    if not spacy.util.is_package(name):
        spacy.cli.download(name)          # <- hits GitHub at import time
    self.nlp = spacy.load(name, enable=['tok2vec', 'tagger'])

so constructing an English `KPipeline` reaches out to the network on first use.
`en_core_web_sm` is not on PyPI (explosion only ships it as a GitHub release
wheel), and pip needs temp dirs this sandbox denies — so we fetch the wheel and
unpack it straight into the venv's site-packages, which is exactly what
`pip install <wheel>` would do for a pure-Python wheel.

    .venv\\Scripts\\python.exe tools\\fetch_spacy_en_model.py
"""
from __future__ import annotations

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITE = ROOT / ".venv" / "Lib" / "site-packages"

VERSION = "3.8.0"
NAME = f"en_core_web_sm-{VERSION}-py3-none-any.whl"
URLS = [
    f"https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-{VERSION}/{NAME}",
    f"https://ghfast.top/https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-{VERSION}/{NAME}",
]


def fetch(dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 12_000_000:
        print(f"cached: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    last: Exception | None = None
    for url in URLS:
        try:
            print(f"GET {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "spacy-model-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
                while True:
                    buf = r.read(512 * 1024)
                    if not buf:
                        break
                    fh.write(buf)
            print(f"  -> {dest.stat().st_size / 1e6:.1f} MB")
            return dest
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  FAIL {type(exc).__name__}: {exc}")
    raise RuntimeError(f"all mirrors failed: {last}")


def main() -> int:
    if not SITE.is_dir():
        print(f"site-packages not found: {SITE}")
        return 2
    dest = ROOT / "cache" / "wheels" / NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    fetch(dest)

    print(f"unpacking into {SITE}")
    with zipfile.ZipFile(dest) as z:
        names = z.namelist()
        z.extractall(SITE)
    print(f"  {len(names)} entries")

    sys.path.insert(0, str(SITE))
    import spacy  # noqa: PLC0415

    ok = spacy.util.is_package("en_core_web_sm")
    print(f"spacy {spacy.__version__}  is_package('en_core_web_sm') = {ok}")
    if not ok:
        return 1
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    doc = nlp("Kokoro runs entirely offline.")
    print(f"smoke: {[(t.text, t.tag_) for t in doc]}")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
