"""Confere que o caminho da interface (quadro a quadro, como na webcam) gera a mesma entrada do dataset.

Uso: uv run python scripts/testa_features.py

Passa um vídeo do NATOPS quadro a quadro pelo LandmarkExtractor + SequenceBuffer, do jeito que a
interface faz com a webcam, e compara a janela com a mesma janela do data/dataset.npz. Se der
diferente, o modelo vai bem no teste e mal na demo. Precisa do dataset.npz e do
dataset_origem.json (gerados pelo notebook).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import natops  # noqa: E402
from src.features import FrameRateLimiter, LandmarkExtractor, SequenceBuffer  # noqa: E402

PESSOA, GESTO = 1, 12


def testa_janela_igual_ao_dataset():
    data = np.load(ROOT / "data" / "dataset.npz")
    origem = json.loads((ROOT / "data" / "dataset_origem.json").read_text())
    # janelas de gesto desse vídeo: (índice no X, quadro em que a janela termina)
    alvos = {o["fim"]: i for i, o in enumerate(origem) if o["pessoa"] == PESSOA and o["gesto"] == GESTO and o["rep"] > 0}

    cap = cv2.VideoCapture(str(natops.video_path(ROOT / "data" / "natops", PESSOA, GESTO)))
    extractor, buffer = LandmarkExtractor(), SequenceBuffer(natops.T)
    quadro, conferidas, pior = 0, 0, 0.0
    while conferidas < 3:
        ok, frame = cap.read()
        if not ok:
            break
        buffer.add(extractor(frame, quadro * 50))   # 20 FPS = um quadro a cada 50 ms
        quadro += 1
        if quadro in alvos and buffer.ready():
            diff = np.abs(buffer.window() - data["X"][alvos[quadro]]).max()
            pior = max(pior, diff)
            conferidas += 1
    cap.release()
    extractor.close()
    assert conferidas == 3, "não achou as janelas desse vídeo no dataset"
    assert pior < 1e-4, f"janela da interface diferente da do dataset (diferença máxima {pior})"
    print(f"ok: {conferidas} janelas iguais às do dataset (diferença máxima {pior:.1e})")


def testa_limita_a_20_fps():
    limiter = FrameRateLimiter(20)
    passaram = sum(limiter(i * 1000 / 30) for i in range(300))   # 10 s de webcam a 30 FPS
    assert 195 <= passaram <= 205, passaram
    print(f"ok: de 300 quadros a 30 FPS, passaram {passaram} (~20 por segundo)")


if __name__ == "__main__":
    testa_limita_a_20_fps()
    testa_janela_igual_ao_dataset()
