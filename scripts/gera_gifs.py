"""Gera os GIFs da colinha da interface: uma repetição de cada gesto, tirada do NATOPS.

Uso: uv run python scripts/gera_gifs.py
Salva em app/gifs/<gesto>.gif. Precisa dos vídeos (scripts/download_natops.py).

Os GIFs são espelhados: na interface a pessoa se vê como num espelho, então o GIF
mostra o gesto do jeito que ela deve ver a si mesma na tela.
"""

import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import natops  # noqa: E402

PESSOA, REPETICAO = 1, 5   # pessoa do treino; a mesma repetição que o notebook mostra na seção 1
LARGURA = 180
PASSO = 2       # um quadro sim, outro não: 10 quadros/s bastam pra entender o gesto e o GIF fica leve
CORES = 64
OUT_DIR = ROOT / "app" / "gifs"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    segments = natops.parse_segmentation(ROOT / "data" / "natops" / "segmentation.txt")
    for gesto, nome in natops.GESTURES.items():
        s = next(s for s in segments if s.pessoa == PESSOA and s.gesto == gesto and s.rep == REPETICAO)
        cap = cv2.VideoCapture(str(natops.video_path(ROOT / "data" / "natops", PESSOA, gesto)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s.inicio)
        frames = []
        for i in range(s.inicio, s.fim + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if (i - s.inicio) % PASSO:
                continue
            frame = cv2.flip(frame, 1)   # espelhado, como a pessoa se vê na tela
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (LARGURA, LARGURA * h // w), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).quantize(CORES))
        cap.release()
        out = OUT_DIR / f"{nome.lower().replace(' ', '_')}.gif"
        # 50 ms x PASSO por quadro: o gesto continua na velocidade real
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=50 * PASSO, loop=0, optimize=True)
        print(f"{out.relative_to(ROOT)}: {len(frames)} quadros, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
