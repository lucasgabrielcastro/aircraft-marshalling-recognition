"""Interface em Gradio: reconhece os sinais de balizamento na webcam ou num vídeo enviado.

Uso (na raiz do projeto): uv run python app/app.py
Abre em http://127.0.0.1:7860

Usa o mesmo src/features.py do dataset (pontos do MediaPipe, janela de 40 quadros a 20 FPS)
e dois modelos salvos em pesos/: lstm.pt (gravado pelo notebook) e transformer.pt.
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


NOMES = {"lstm": "LSTM", "transformer": "Transformer", "gru": "GRU", "mlp": "MLP"}

# os dois modelos comparados na interface: recebem a mesma janela, cada um com sua cor
MODELOS = []
# lstm.pt e não final.pt: o final.pt é o modelo escolhido pelo notebook, que pode mudar de um treino pro outro
for arquivo, cor in [("lstm.pt", "#f97316"), ("transformer.pt", "#8b5cf6")]:   # laranja, roxo
    model, ckpt = load_model(ROOT / "pesos" / arquivo)
    MODELOS.append({"nome": NOMES.get(ckpt["tipo"], ckpt["tipo"]), "model": model, "ckpt": ckpt, "cor": cor})

MODEL, CKPT = MODELOS[0]["model"], MODELOS[0]["ckpt"]
CLASSES = CKPT["classes"]
assert all(m["ckpt"]["classes"] == CLASSES and m["ckpt"]["T"] == CKPT["T"] for m in MODELOS), \
    "os modelos precisam ter as mesmas classes e o mesmo T"


def predict(window, model=None, ckpt=None):
    """Janela [T, 150] -> probabilidades [num_classes], com a padronização do treino de cada modelo."""
    model, ckpt = model or MODEL, ckpt or CKPT
    x = (torch.from_numpy(window) - ckpt["mean"]) / ckpt["std"]
    with torch.no_grad():
        return model(x[None].float()).softmax(-1)[0].numpy()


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
    """Parte fixa do cartão: o nome e o GIF do gesto. Desenhada uma vez, pro GIF não reiniciar."""
    path = GIFS / f"{classe.lower().replace(' ', '_')}.gif"
    if classe == "neutro" or not path.exists():
        imagem = ('<div style="aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;'
                  'background:#f1f5f9;border-radius:6px;font-size:13px;color:#475569;text-align:center">'
                  'parado,<br>braços abaixados</div>')
    else:
        b64 = base64.b64encode(path.read_bytes()).decode()
        imagem = f'<img src="data:image/gif;base64,{b64}" style="width:100%;border-radius:6px;display:block">'
    return f'<div style="text-align:center;font-weight:600;margin-bottom:4px">{COMANDOS[classe]}</div>{imagem}'


def card_bars_html(k, probs_por_modelo, escolhas):
    """Parte que muda a cada quadro: as barras dos modelos, sobrepostas em cima do GIF.

    Cada modelo tem sua cor. A classe `escolhido-<i>` marca o cartão escolhido pelo modelo i;
    o CSS (CARD_CSS) usa isso pra desenhar o contorno do cartão na cor do modelo.
    """
    barras, textos, marcas = [], [], []
    for i, (m, probs) in enumerate(zip(MODELOS, probs_por_modelo)):
        p = probs[k]
        barras.append(f'<div style="position:absolute;left:0;top:0;bottom:0;width:{p * 100:.0f}%;'
                      f'background:{m["cor"]};opacity:0.7;border-radius:4px"></div>')
        textos.append(f'<span style="color:{m["cor"]}">{p:.0%}</span>')
        if escolhas[i] == k:
            marcas.append(f'<span class="escolhido-{i}"></span>')
    return (f'{"".join(marcas)}<div style="background:rgba(255,255,255,0.85);border-radius:0 0 6px 6px;'
            f'padding:3px 5px">'
            f'<div style="display:flex;justify-content:space-between;font-size:13px;font-weight:700">'
            f'{"".join(textos)}</div>'
            f'<div style="position:relative;height:10px;background:#e2e8f0;border-radius:4px">{"".join(barras)}</div>'
            f'</div>')


def cards_update(probs_por_modelo):
    """Um conjunto de barras por cartão; marca o comando decidido por cada modelo (nenhum se não tiver certeza)."""
    if probs_por_modelo is None:
        return [""] * len(CLASSES)
    escolhas = []
    for probs in probs_por_modelo:
        comando, top = decide(probs)
        escolhas.append(top if comando != COMANDOS["neutro"] else NEUTRO_IDX)
    return [card_bars_html(k, probs_por_modelo, escolhas) for k in range(len(CLASSES))]


NEUTRO_IDX = CLASSES.index("neutro")

# barras em cima da parte de baixo do GIF, e contorno do cartão na cor de cada modelo
CARD_CSS = f"""
.barras {{ margin-top: -42px !important; position: relative; z-index: 5; pointer-events: none; }}
.card {{ border-radius: 8px; }}
.card:has(.escolhido-0) {{ box-shadow: 0 0 0 3px {MODELOS[0]["cor"]}; }}
.card:has(.escolhido-1) {{ outline: 3px solid {MODELOS[1]["cor"]}; outline-offset: 5px; }}
"""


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
        self.history = [deque(maxlen=SUAVIZACAO) for _ in MODELOS]   # uma suavização por modelo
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
            window = session.window.window()   # a mesma janela para os dois modelos
            for m, history in zip(MODELOS, session.history):
                history.append(predict(window, m["model"], m["ckpt"]))

    draw_points(frame_bgr, session.points)
    view = cv2.cvtColor(cv2.flip(frame_bgr, 1), cv2.COLOR_BGR2RGB)   # de volta ao espelho, só pra tela

    a = session.arrivals
    fps = (len(a) - 1) * 1000 / (a[-1] - a[0]) if len(a) > 1 and a[-1] > a[0] else 0
    h, w = frame_rgb.shape[:2]
    medidas = (f'<div style="color:#64748b;font-size:14px">chegam {fps:.0f} quadros/s (os modelos foram '
               f'treinados a 20) · MediaPipe {np.mean(session.mediapipe_ms):.0f} ms/quadro · webcam {w}×{h}</div>')
    if not session.history[0]:
        status = (f'<div style="font-size:22px;font-weight:600">Preparando: '
                  f'{session.window.seconds():.1f} de 2,0 s</div>{medidas}')
        return view, status, session, *cards_update(None)
    probs_por_modelo = [np.mean(h, axis=0) for h in session.history]
    comandos = "".join(
        f'<div style="color:{m["cor"]};font-size:26px;font-weight:700">{m["nome"]}: {decide(p)[0]}</div>'
        for m, p in zip(MODELOS, probs_por_modelo))
    status = f'<div style="display:flex;gap:40px;flex-wrap:wrap">{comandos}</div>{medidas}'
    return view, status, session, *cards_update(probs_por_modelo)


def on_video(path):
    """Passa o vídeo inteiro pela mesma janela deslizante e lista os comandos de cada modelo."""
    if path is None:
        return None, ""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    extractor, buffer, limiter = LandmarkExtractor(), TimedWindow(CKPT["T"]), FrameRateLimiter(20)
    history = [deque(maxlen=SUAVIZACAO) for _ in MODELOS]
    all_probs = [[] for _ in MODELOS]
    timeline = []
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
                window = buffer.window()   # a mesma janela para os dois modelos
                comandos = []
                for m, h, todas in zip(MODELOS, history, all_probs):
                    h.append(predict(window, m["model"], m["ckpt"]))
                    probs = np.mean(h, axis=0)
                    todas.append(probs)
                    comandos.append(decide(probs)[0])
                timeline.append((t_ms / 1000, tuple(comandos)))
    finally:
        cap.release()
        extractor.close()
    if not timeline:
        return None, "O vídeo é curto demais: precisa de pelo menos 2 s."

    # junta os trechos seguidos em que os comandos dos dois modelos não mudam
    trechos = []
    for t, comandos in timeline:
        if trechos and trechos[-1][2] == comandos:
            trechos[-1][1] = t
        else:
            trechos.append([t, t, comandos])
    nomes = " | ".join(m["nome"] for m in MODELOS)
    linhas = [f"| de | até | {nomes} |", "|---|---|" + "---|" * len(MODELOS)]
    linhas += [f"| {a:.1f} s | {b:.1f} s | {' | '.join(c)} |" for a, b, c in trechos]
    media = "".join(
        f'<div style="color:{m["cor"]};font-weight:700;margin:8px 0 4px">{m["nome"]} (média do vídeo)</div>'
        + bars_html(np.mean(todas, axis=0))
        for m, todas in zip(MODELOS, all_probs))
    return media, "\n".join(linhas)


with gr.Blocks(title="Balizador de aeronaves") as demo:
    gr.Markdown(
        "# Reconhecimento de sinais de balizamento\n"
        f"Modelos: **<span style='color:{MODELOS[0]['cor']}'>{MODELOS[0]['nome']}</span>** e "
        f"**<span style='color:{MODELOS[1]['cor']}'>{MODELOS[1]['nome']}</span>**, a mesma janela de "
        f"{CKPT['T']} quadros (2 s a 20 FPS) para os dois. "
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
        status = gr.HTML()
        # colinha: um cartão por classe, com o GIF (fixo) e as barras dos modelos por cima (atualizadas)
        bars = []
        with gr.Row(equal_height=True):
            for classe in CLASSES:
                with gr.Column(min_width=110, elem_classes="card"):
                    gr.HTML(gif_html(classe), padding=False)
                    bars.append(gr.HTML(padding=False, elem_classes="barras"))
        webcam.stream(on_frame, [webcam, session], [annotated, status, session, *bars],
                      stream_every=0.05, time_limit=None, show_progress="hidden")
    with gr.Tab("Enviar vídeo"):
        gr.Markdown("Usa os dois modelos, com a mesma janela deslizante da webcam.")
        video = gr.Video(sources=["upload"], label="Vídeo (sem espelho)")
        video_probs = gr.HTML()
        video_timeline = gr.Markdown()
        gr.Button("Reconhecer", variant="primary").click(on_video, video, [video_probs, video_timeline])


if __name__ == "__main__":
    demo.launch(css=CARD_CSS)
