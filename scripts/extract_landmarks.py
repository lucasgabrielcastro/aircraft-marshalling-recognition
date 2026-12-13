"""Extrai os pontos do MediaPipe de todos os vídeos baixados e salva um .npy por vídeo.

Uso: uv run python scripts/extract_landmarks.py [--workers 8]

Salva em data/landmarks/gNNsSS.npy os pontos em pixels, sem normalizar ([quadros, 75, 2]).
A normalização é feita depois (src/features.normalize), então dá pra mudar ela sem rodar
o MediaPipe de novo. Vídeos que já têm o .npy são pulados.
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import download_models, extract_video  # noqa: E402

NATOPS_DIR = ROOT / "data" / "natops"
OUT_DIR = ROOT / "data" / "landmarks"


def process(video):
    out = OUT_DIR / f"{video.stem}.npy"
    if out.exists():
        return video.stem, None
    start = time.time()
    points = extract_video(video)
    np.save(out, points)
    return video.stem, time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    download_models()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(NATOPS_DIR.glob("gesture*/*.avi"))
    print(f"{len(videos)} vídeos, {args.workers} processos")
    with Pool(args.workers) as pool:
        for i, (name, seconds) in enumerate(pool.imap_unordered(process, videos), 1):
            status = "já existia" if seconds is None else f"{seconds:.0f} s"
            print(f"[{i}/{len(videos)}] {name} ({status})", flush=True)


if __name__ == "__main__":
    main()
