"""Leitura do NATOPS: segmentation.txt, recorte das repetições e da classe neutro, e o dataset.npz.

O segmentation.txt tem um bloco por (pessoa, gesto):

    1,12,20          <- pessoa 1, gesto 12, 20 repetições
    1:41,120         <- repetição 1 vai do quadro 41 ao 120
    2:123,196
    ...

Os quadros começam em 1 (o arquivo foi feito no MATLAB), então o quadro 41 é o índice 40 do vídeo.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# os 6 gestos do projeto, na ordem das classes (a mesma ordem do notebook e da interface)
GESTURES = {12: "Move Ahead", 13: "Turn Left", 14: "Turn Right", 16: "Slow Down", 17: "Stop", 24: "Cut Engine"}
CLASSES = list(GESTURES.values()) + ["neutro"]
NEUTRO = CLASSES.index("neutro")
T = 40  # quadros por janela: 2 s a 20 FPS


@dataclass
class Segment:
    pessoa: int
    gesto: int       # número do gesto no NATOPS
    rep: int         # 1 a 20
    inicio: int      # índice do primeiro quadro (começando em 0)
    fim: int         # índice do último quadro (inclusive)

    @property
    def tamanho(self):
        return self.fim - self.inicio + 1


def parse_segmentation(path):
    """Lê o segmentation.txt inteiro e devolve um Segment por repetição.

    O próprio arquivo avisa que, quando faltava uma repetição, os autores repetiram a
    anterior (ex.: pessoa 5, gesto 12, repetição 20). Essas cópias são descartadas,
    senão a mesma janela entraria duas vezes no dataset.
    """
    segments, header, anterior = [], None, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line == "<eof>":  # o arquivo termina com essa marca
            break
        if not line or line.startswith("//"):
            continue
        if ":" not in line:
            pessoa, gesto, _ = map(int, line.split(","))
            header, anterior = (pessoa, gesto), None
            continue
        rep, intervalo = line.split(":")
        # strip(",") porque tem linha com vírgula sobrando no arquivo original ("13:507,541,")
        inicio, fim = map(int, intervalo.strip(",").split(","))
        if (inicio, fim) == anterior:
            continue  # repetição copiada
        anterior = (inicio, fim)
        segments.append(Segment(header[0], header[1], int(rep), inicio - 1, fim - 1))
    return segments


def video_path(natops_dir, pessoa, gesto):
    return Path(natops_dir) / f"gesture{gesto:02d}" / f"g{gesto:02d}s{pessoa:02d}.avi"


def landmarks_path(landmarks_dir, pessoa, gesto):
    return Path(landmarks_dir) / f"g{gesto:02d}s{pessoa:02d}.npy"


def center_window(inicio, fim, n_frames, t=T):
    """Janela de t quadros centrada no trecho [inicio, fim], sem sair do vídeo."""
    meio = (inicio + fim) // 2
    start = min(max(meio - t // 2, 0), n_frames - t)
    return start, start + t


def frame_speed(x, suavizar=5):
    """Velocidade dos braços em cada quadro de uma sequência normalizada [n, 150]: deslocamento
    médio de ombros, cotovelos e punhos (pontos 11 a 16) em relação ao quadro anterior,
    com média móvel pra tirar a tremida do MediaPipe."""
    braco = x.reshape(len(x), -1, 2)[:, 11:17]
    v = np.linalg.norm(np.diff(braco, axis=0), axis=2).mean(axis=1)
    v = np.concatenate([v[:1], v])
    return np.convolve(v, np.ones(suavizar) / suavizar, mode="same")


def motion(x):
    """Velocidade média dos braços numa sequência normalizada [n, 150]."""
    return float(frame_speed(x, suavizar=1)[1:].mean()) if len(x) > 1 else 0.0


def still_run(speed, a, b, limite):
    """Maior trecho seguido de quadros parados (velocidade < limite) dentro de [a, b)."""
    melhor, inicio = (a, a), None
    for i in range(a, b + 1):
        parado = i < b and speed[i] < limite
        if parado and inicio is None:
            inicio = i
        elif not parado and inicio is not None:
            if i - inicio > melhor[1] - melhor[0]:
                melhor = (inicio, i)
            inicio = None
    return melhor


def neutral_intervals(reps, speed, folga=25, limite=0.02):
    """Trechos neutros de um vídeo: a pessoa parada com os braços abaixados entre duas repetições.

    Olhando os pontos, cada repetição do NATOPS começa e termina com os braços abaixados e
    parados, e o segmentation.txt marca o começo e o fim da repetição perto desse repouso.
    Então, em cada passagem de uma repetição pra próxima, procuramos o maior trecho de
    quadros parados entre `folga` quadros antes do fim de uma e `folga` depois do começo da
    outra.

    O começo do vídeo, antes da 1ª repetição, NÃO é neutro: ali a pessoa está abaixando os
    braços abertos (posição inicial da gravação), o que tem bastante movimento.
    """
    reps = sorted(reps, key=lambda s: s.inicio)
    trechos = []
    for atual, prox in zip(reps, reps[1:]):
        a = max(atual.fim - folga, atual.inicio)
        b = min(prox.inicio + folga, prox.fim, len(speed))
        trechos.append(still_run(speed, a, b, limite))
    return trechos


def pad_to(x, t=T):
    """Completa uma sequência curta até t quadros indo e voltando nela (1, 2, ..., n, n-1, ..., 1, 2, ...).

    Só é usado no neutro, onde a pessoa está parada. Ir e voltar mantém a tremida natural
    dos pontos e não cria salto entre o fim e o começo, o que aconteceria repetindo o trecho
    do começo. Repetir só o último quadro deixaria a janela parada demais, sem a tremida
    que o MediaPipe tem de verdade.
    """
    if len(x) >= t:
        return x[:t]
    ida_e_volta = np.concatenate([x, x[-2:0:-1]]) if len(x) > 2 else x
    reps = -(-t // len(ida_e_volta))
    return np.concatenate([ida_e_volta] * reps)[:t]


def build_dataset(segments, load_video, t=T, min_neutro=8, neutro_por_pessoa=20, seed=42):
    """Monta X [N, t, 150], y [N], pessoa [N] e uma lista com a origem de cada janela.

    load_video(pessoa, gesto) devolve os pontos normalizados do vídeo inteiro, [quadros, 150].

    - Gestos: uma janela de t quadros centrada em cada repetição.
    - Neutro: os trechos parados entre repetições (neutral_intervals) com pelo menos
      min_neutro quadros, completados até t repetindo o último quadro. Como aparecem até 19
      por vídeo, sorteamos neutro_por_pessoa por pessoa, pra o neutro ficar com um tamanho
      parecido com o dos gestos (20 repetições x 20 pessoas = 400) e ter todas as pessoas.
    """
    X, y, pessoa, origem = [], [], [], []
    candidatos = {}  # pessoa -> lista de (janela, origem) do neutro
    por_video = {}
    for s in segments:
        por_video.setdefault((s.pessoa, s.gesto), []).append(s)

    for (p, g), reps in sorted(por_video.items()):
        if g not in GESTURES:
            continue
        x = load_video(p, g)
        classe = CLASSES.index(GESTURES[g])
        for s in reps:
            a, b = center_window(s.inicio, s.fim, len(x), t)
            X.append(x[a:b]); y.append(classe); pessoa.append(p)
            origem.append({"pessoa": p, "gesto": g, "rep": s.rep, "inicio": a, "fim": b})

        for a, b in neutral_intervals(reps, frame_speed(x)):
            if b - a < min_neutro:
                continue
            a, b = center_window(a, b - 1, len(x), t) if b - a > t else (a, b)
            candidatos.setdefault(p, []).append((pad_to(x[a:b], t), {"pessoa": p, "gesto": g, "rep": 0, "inicio": a, "fim": b}))

    rng = np.random.default_rng(seed)
    for p, lista in sorted(candidatos.items()):
        for i in sorted(rng.permutation(len(lista))[:neutro_por_pessoa]):
            janela, info = lista[i]
            X.append(janela); y.append(NEUTRO); pessoa.append(p); origem.append(info)

    return (np.stack(X).astype(np.float32), np.array(y, dtype=np.int64),
            np.array(pessoa, dtype=np.int64), origem)


def split_by_person(pessoas, seed=42):
    """Divide as 20 pessoas em 14 treino, 3 validação e 3 teste (sempre a mesma divisão pra mesma seed)."""
    people = np.unique(pessoas)
    assert len(people) == 20, "a divisão 14/3/3 pressupõe 20 pessoas"
    rng = np.random.default_rng(seed)
    rng.shuffle(people)
    return {"treino": sorted(people[:14].tolist()), "validacao": sorted(people[14:17].tolist()),
            "teste": sorted(people[17:].tolist())}


def save_split(split, path):
    Path(path).write_text(json.dumps(split, indent=2))
