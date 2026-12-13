"""Interface em Gradio: reconhece os sinais de balizamento na webcam ou num vídeo enviado.

Uso (na raiz do projeto): uv run python app/app.py
Abre em http://127.0.0.1:7860

Usa o mesmo src/features.py do dataset (pontos do MediaPipe, janela de 40 quadros a 20 FPS)
e o modelo salvo pelo notebook em pesos/final.pt.
"""

import base64
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import N_POSE, FrameRateLimiter, LandmarkExtractor, normalize  # noqa: E402
from src.transformer import load_transformer  # noqa: E402

PESOS = ROOT / "pesos" / "final.pt"
SUAVIZACAO = 5   # média das últimas 5 previsões (0,25 s a 20 FPS)
LIMIAR = 0.6     # abaixo disso, "nenhum comando"

COMANDOS = {
    "Move Ahead": "Siga em frente",
    "Turn Left": "Vire à esquerda",
    "Turn Right": "Vire à direita",
    "Slow Down": "Diminua a velocidade",
    "Stop": "Pare",
    "Cut Engine": "Corte o motor",
    "neutro": "Nenhum comando",
}


# --- cópia das classes da seção 5 do notebook (Bruna), sem mudança ---
# (enquanto os modelos não estão em src/; o load_state_dict dá erro se a cópia ficar diferente)
class MLP(nn.Module):
    def __init__(self, T, F, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(T * F, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class SequenceModel(nn.Module):
    def __init__(self, layer, output_size, dropout=0.3):
        super().__init__()
        self.layer = layer
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(layer.hidden_size, output_size)

    def forward(self, x):
        outputs, _ = self.layer(x)
        return self.fc(self.dropout(outputs[:, -1]))


def build_model(tipo, n_frames, n_features, num_classes, hidden=128):
    if tipo == "mlp":
        return MLP(n_frames, n_features, num_classes)
    layer_class = {"gru": nn.GRU, "lstm": nn.LSTM}[tipo]
    layer = layer_class(input_size=n_features, hidden_size=hidden, batch_first=True)
    return SequenceModel(layer, num_classes)
# --- fim da cópia ---


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["tipo"] == "transformer":
        return load_transformer(path)
    model = build_model(ckpt["tipo"], ckpt["T"], ckpt["F"], len(ckpt["classes"]), ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


MODEL, CKPT = load_model(PESOS)
CLASSES = CKPT["classes"]


def predict(window):
    """Janela [T, 150] do SequenceBuffer -> probabilidades [num_classes]."""
    x = (torch.from_numpy(window) - CKPT["mean"]) / CKPT["std"]
    with torch.no_grad():
        return MODEL(x[None].float()).softmax(-1)[0].numpy()


class TimedWindow:
    """Janela de T quadros cobrindo sempre T x 50 ms (2 s), como no NATOPS a 20 FPS.

    Se os quadros chegam mais devagar que 20 por segundo, cada um dos T instantes da janela
    usa o quadro recebido mais próximo no tempo; assim o gesto não parece mais lento pro modelo.
    A 20 FPS exatos, dá a mesma janela do SequenceBuffer do src/features.py.
    """

    def __init__(self, t=40, step_ms=50):
        self.t, self.step_ms = t, step_ms
        self.times, self.frames = deque(), deque()

    def add(self, t_ms, points):
        self.times.append(t_ms)
        self.frames.append(points)
        # guarda só o necessário pra cobrir a janela (mais um quadro antes dela)
        while len(self.times) > 2 and self.times[1] <= t_ms - (self.t - 1) * self.step_ms:
            self.times.popleft()
            self.frames.popleft()

    def seconds(self):
        return (self.times[-1] - self.times[0]) / 1000 if self.times else 0.0

    def ready(self):
        return self.times and self.times[-1] - self.times[0] >= (self.t - 1) * self.step_ms - self.step_ms / 2

    def window(self):
        """[T, 150] normalizado, igual a uma linha do X do dataset.npz (antes da padronização)."""
        times = np.array(self.times)
        targets = times[-1] - self.step_ms * np.arange(self.t - 1, -1, -1)
        nearest = np.abs(times[None, :] - targets[:, None]).argmin(axis=1)
        return normalize(np.stack([self.frames[i] for i in nearest]))


def decide(probs):
    """Comando mostrado na tela: o mais provável, ou nenhum se o modelo não tiver certeza."""
    top = int(probs.argmax())
    if CLASSES[top] == "neutro" or probs[top] < LIMIAR:
        return COMANDOS["neutro"], top
    return COMANDOS[CLASSES[top]], top


def bars_html(probs):
    """Probabilidades em grade de 3 colunas; a classe mais provável fica destacada."""
    if probs is None:
        return ""
    top = int(np.argmax(probs))
    cards = []
    for k, (classe, p) in enumerate(zip(CLASSES, probs)):
        cor = "#16a34a" if k == top else "#64748b"
        cards.append(
            f'<div style="border:1px solid #cbd5e1;border-radius:8px;padding:8px 10px;'
            f'{"outline:2px solid " + cor + ";" if k == top else ""}">'
            f'<div style="display:flex;justify-content:space-between;font-size:15px">'
            f'<span>{COMANDOS[classe]}</span><b>{p:.0%}</b></div>'
            f'<div style="background:#e2e8f0;border-radius:4px;height:10px;margin-top:6px">'
            f'<div style="background:{cor};width:{p * 100:.0f}%;height:10px;border-radius:4px"></div></div></div>'
        )
    return f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">{"".join(cards)}</div>'


GIFS = ROOT / "app" / "gifs"   # gerados por scripts/gera_gifs.py


def gif_html(classe):
    """Parte fixa do cartão: o GIF do gesto e o nome. Desenhada uma vez, pro GIF não reiniciar."""
    path = GIFS / f"{classe.lower().replace(' ', '_')}.gif"
    if classe == "neutro" or not path.exists():
        imagem = ('<div style="aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;'
                  'background:#f1f5f9;border-radius:6px;font-size:13px;color:#475569;text-align:center">'
                  'parado,<br>braços abaixados</div>')
    else:
        b64 = base64.b64encode(path.read_bytes()).decode()
        imagem = f'<img src="data:image/gif;base64,{b64}" style="width:100%;border-radius:6px;display:block">'
    return f'{imagem}<div style="text-align:center;font-weight:600;margin-top:4px">{COMANDOS[classe]}</div>'


def card_bar_html(p, destaque):
    """Parte que muda a cada quadro: a barra de probabilidade, verde no gesto reconhecido."""
    cor = "#16a34a" if destaque else "#94a3b8"
    return (f'<div style="border-radius:6px;padding:4px 6px;{"background:#dcfce7;" if destaque else ""}">'
            f'<div style="text-align:center;font-size:14px;{"font-weight:700;" if destaque else ""}">{p:.0%}</div>'
            f'<div style="background:#e2e8f0;border-radius:4px;height:8px">'
            f'<div style="background:{cor};width:{p * 100:.0f}%;height:8px;border-radius:4px"></div></div></div>')


def cards_update(probs):
    """Uma barra por classe; destaca o comando decidido (nenhum destaque se o modelo não tiver certeza)."""
    if probs is None:
        return [""] * len(CLASSES)
    comando, top = decide(probs)
    return [card_bar_html(p, k == top and (comando != COMANDOS["neutro"] or CLASSES[k] == "neutro"))
            for k, p in enumerate(probs)]


def draw_points(frame_bgr, points):
    if points is None or np.isnan(points[:N_POSE]).any():
        return
    for i, (x, y) in enumerate(points):
        if i >= N_POSE and x == 0 and y == 0:
            continue   # mão não detectada
        color = (0, 255, 0) if i < N_POSE else (255, 128, 0)
        cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1)


class Session:
    """Estado de uma sessão de webcam: o MediaPipe acompanha a pessoa de um quadro pro outro."""

    def __init__(self):
        self.extractor = LandmarkExtractor()
        self.window = TimedWindow(CKPT["T"])
        self.limiter = FrameRateLimiter(20)
        self.history = deque(maxlen=SUAVIZACAO)
        self.start = time.monotonic()
        self.points = None
        self.arrivals = deque(maxlen=20)      # horário de chegada dos quadros, pra medir quadros/s
        self.mediapipe_ms = deque(maxlen=20)  # tempo do MediaPipe por quadro


def on_frame(frame_rgb, session):
    if frame_rgb is None:
        return None, "", session, *cards_update(None)
    if session is None:
        session = Session()

    # o Gradio manda o quadro espelhado (como a pessoa se vê na tela); o modelo treinou sem espelho
    frame_bgr = cv2.flip(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), 1)
    t_ms = (time.monotonic() - session.start) * 1000
    session.arrivals.append(t_ms)
    if session.limiter(t_ms):
        t0 = time.perf_counter()
        session.points = session.extractor(frame_bgr, t_ms)
        session.mediapipe_ms.append((time.perf_counter() - t0) * 1000)
        session.window.add(t_ms, session.points)
        if session.window.ready():
            session.history.append(predict(session.window.window()))

    draw_points(frame_bgr, session.points)
    view = cv2.cvtColor(cv2.flip(frame_bgr, 1), cv2.COLOR_BGR2RGB)   # de volta ao espelho, só pra tela

    a = session.arrivals
    fps = (len(a) - 1) * 1000 / (a[-1] - a[0]) if len(a) > 1 and a[-1] > a[0] else 0
    h, w = frame_rgb.shape[:2]
    medidas = (f"chegam {fps:.0f} quadros/s (o modelo foi treinado a 20) · "
               f"MediaPipe {np.mean(session.mediapipe_ms):.0f} ms/quadro · webcam {w}×{h}")
    if not session.history:
        return view, f"### Preparando: {session.window.seconds():.1f} de 2,0 s\n{medidas}", session, *cards_update(None)
    probs = np.mean(session.history, axis=0)
    comando, _ = decide(probs)
    return view, f"## {comando}\n{medidas}", session, *cards_update(probs)


def on_video(path):
    """Passa o vídeo inteiro pela mesma janela deslizante e lista os comandos reconhecidos."""
    if path is None:
        return None, ""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    extractor, buffer, limiter = LandmarkExtractor(), TimedWindow(CKPT["T"]), FrameRateLimiter(20)
    history, timeline, all_probs = deque(maxlen=SUAVIZACAO), [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = i * 1000 / fps
            i += 1
            if not limiter(t_ms):
                continue
            buffer.add(t_ms, extractor(frame, t_ms))
            if buffer.ready():
                history.append(predict(buffer.window()))
                probs = np.mean(history, axis=0)
                all_probs.append(probs)
                timeline.append((t_ms / 1000, decide(probs)[0]))
    finally:
        cap.release()
        extractor.close()
    if not timeline:
        return None, "O vídeo é curto demais: precisa de pelo menos 2 s."

    # junta os trechos seguidos com o mesmo comando
    trechos = []
    for t, comando in timeline:
        if trechos and trechos[-1][2] == comando:
            trechos[-1][1] = t
        else:
            trechos.append([t, t, comando])
    linhas = ["| de | até | comando |", "|---|---|---|"]
    linhas += [f"| {a:.1f} s | {b:.1f} s | {c} |" for a, b, c in trechos]
    return bars_html(np.mean(all_probs, axis=0)), "\n".join(linhas)


with gr.Blocks(title="Balizador de aeronaves") as demo:
    gr.Markdown(
        "# Reconhecimento de sinais de balizamento\n"
        f"Modelo: **{CKPT['tipo'].upper()}**, janela de {CKPT['T']} quadros (2 s a 20 FPS). "
        "Fique de corpo inteiro, da cintura para cima, com os braços visíveis."
    )
    with gr.Tab("Webcam ao vivo"):
        session = gr.State(None)
        with gr.Row(equal_height=True):
            webcam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam",
                              webcam_options=gr.WebcamOptions(mirror=True, constraints={
                                  "video": {"width": {"ideal": 640}, "height": {"ideal": 480}}}))
            # JPEG: o padrão (WebP) leva ~90 ms por quadro pra codificar; o JPEG, ~4 ms
            annotated = gr.Image(label="Pontos do MediaPipe", format="jpeg")
        status = gr.Markdown()
        # colinha: um cartão por classe, com o GIF (fixo) e a barra de probabilidade (atualizada)
        bars = []
        with gr.Row(equal_height=True):
            for classe in CLASSES:
                with gr.Column(min_width=110):
                    gr.HTML(gif_html(classe))
                    bars.append(gr.HTML())
        webcam.stream(on_frame, [webcam, session], [annotated, status, session, *bars],
                      stream_every=0.05, time_limit=None, show_progress="hidden")
    with gr.Tab("Enviar vídeo"):
        video = gr.Video(sources=["upload"], label="Vídeo (sem espelho)")
        video_probs = gr.HTML()
        video_timeline = gr.Markdown()
        gr.Button("Reconhecer", variant="primary").click(on_video, video, [video_probs, video_timeline])


if __name__ == "__main__":
    demo.launch()
