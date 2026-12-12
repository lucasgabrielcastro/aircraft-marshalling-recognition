"""Baixa do NATOPS só os vídeos RGB dos 6 gestos do projeto e o segmentation.txt.

Uso: uv run python scripts/download_natops.py

Os zips do NATOPS trazem RGB, profundidade e máscara (~870 MB por gesto).
O script lê só os AVIs RGB de dentro dos zips com requisições HTTP Range,
então o download total fica em torno de 240 MB. Arquivos já baixados são pulados.
"""

import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://groups.csail.mit.edu/mug/natops/archive/"
GESTURES = [12, 13, 14, 16, 17, 24]  # Move Ahead, Turn Left, Turn Right, Slow Down, Stop, Cut Engine
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "natops"
BLOCK = 8 * 1024 * 1024


def get(req, tries=5):
    """Faz a requisição e devolve (cabeçalhos, corpo), tentando de novo se a conexão cair."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.headers, r.read()
        except OSError as e:
            if attempt == tries - 1:
                raise
            print(f"   falha ({e}); tentando de novo em 10 s")
            time.sleep(10)


class HttpFile:
    """Arquivo remoto somente leitura, com seek, lido em blocos via HTTP Range."""

    def __init__(self, url):
        self.url = url
        headers, _ = get(urllib.request.Request(url, method="HEAD"))
        self.size = int(headers["Content-Length"])
        self.pos = 0
        self.buf_start, self.buf = 0, b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.size + offset][whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.pos + n, self.size)
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            fetch_end = min(max(end, self.pos + BLOCK), self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{fetch_end}"})
            self.buf_start, self.buf = self.pos, get(req)[1]
        data = self.buf[self.pos - self.buf_start : end - self.buf_start]
        self.pos += len(data)
        return data


def download_segmentation():
    out = OUT_DIR / "segmentation.txt"
    if not out.exists():
        out.write_bytes(get(urllib.request.Request(BASE_URL + "segmentation.txt"))[1])
    print(f"ok  {out.relative_to(OUT_DIR.parent.parent)}")


def download_gesture(g):
    with zipfile.ZipFile(HttpFile(f"{BASE_URL}gesture{g:02d}.zip")) as z:
        # RGB: gestureNN/gNNsSS.avi (profundidade termina em d.avi e máscara em m.avi)
        rgb = [i for i in z.infolist() if i.filename.endswith(".avi") and i.filename[-5] not in "dm"]
        for info in rgb:
            out = OUT_DIR / info.filename
            if out.exists() and out.stat().st_size == info.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            tmp.write_bytes(z.read(info))
            tmp.replace(out)
            print(f"ok  {out.relative_to(OUT_DIR.parent.parent)}")
    print(f"gesto {g:02d}: {len(rgb)} vídeos")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download_segmentation()
    for g in GESTURES:
        download_gesture(g)
    print(f"Pronto: {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
