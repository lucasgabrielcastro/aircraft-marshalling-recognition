"""Pontos do corpo e das mãos com o MediaPipe, e a normalização pelos ombros.

Esse arquivo é usado tanto pra montar o dataset quanto pela interface, pra garantir que
os dois processam os pontos do mesmo jeito.

Cada quadro vira 75 pontos (x, y):
    0-32   pose (os 33 pontos do PoseLandmarker)
    33-53  mão esquerda (21 pontos)
    54-74  mão direita (21 pontos)

Quando a mão não é detectada no quadro, os 21 pontos dela ficam zerados.

Como usar na interface (webcam ou vídeo enviado):

    extractor = LandmarkExtractor()
    buffer = SequenceBuffer()                       # guarda os últimos 40 quadros
    ckpt = torch.load("pesos/final.pt", weights_only=True)

    for frame_bgr, t_ms in frames:                  # quadros em ordem, com o tempo em ms
        buffer.add(extractor(frame_bgr, t_ms))
        if buffer.ready():
            x = buffer.window()                                     # [40, 150]
            x = (torch.from_numpy(x) - ckpt["mean"]) / ckpt["std"]  # mesma padronização do treino
            probs = model(x[None]).softmax(-1)[0]                   # [7], na ordem de ckpt["classes"]

Três cuidados pra demo dar o mesmo resultado do teste:
- **20 quadros por segundo.** O NATOPS é 20 FPS, então 40 quadros = 2 s. A webcam costuma
  mandar 30 FPS; aí a janela vira 1,3 s e o gesto parece mais rápido. Pule quadros pra
  ficar perto de 20 por segundo (ver `FrameRateLimiter`).
- **Imagem sem espelho.** O NATOPS não é espelhado. Se a webcam vier espelhada (o Gradio
  espelha por padrão), a esquerda e a direita da pessoa trocam e Turn Left vira Turn Right.
  Desespelhe com `cv2.flip(frame, 1)` ou use `mirror_webcam=False`.
- **Um LandmarkExtractor por vídeo/sessão de webcam**, com o tempo sempre crescente: o
  MediaPipe acompanha a pessoa de um quadro pro outro.
"""

from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
POSE_MODEL = MODELS_DIR / "pose_landmarker_full.task"
HAND_MODEL = MODELS_DIR / "hand_landmarker.task"
MODEL_URLS = {
    POSE_MODEL: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    HAND_MODEL: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}

N_POSE, N_HAND = 33, 21
N_POINTS = N_POSE + 2 * N_HAND  # 75
N_FEATURES = N_POINTS * 2       # 150 (x, y)
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HAND = slice(N_POSE, N_POSE + N_HAND)
RIGHT_HAND = slice(N_POSE + N_HAND, N_POINTS)


def download_models():
    """Baixa os modelos .task do MediaPipe se ainda não estiverem em models/."""
    import urllib.request

    MODELS_DIR.mkdir(exist_ok=True)
    for path, url in MODEL_URLS.items():
        if not path.exists():
            print(f"baixando {path.name}")
            urllib.request.urlretrieve(url, path)


class LandmarkExtractor:
    """Roda pose + mãos em quadros de um mesmo vídeo (ou da webcam), em ordem.

    Devolve os pontos em pixels, sem normalizar: [75, 2]. Pose que não aparece no quadro
    vira NaN (o normalize preenche depois), mão que não aparece vira 0.
    """

    def __init__(self, min_hand_confidence=0.3):
        download_models()
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        ))
        # a resolução do NATOPS é baixa (320x240), então a confiança da mão fica mais baixa que o padrão
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_hand_confidence,
            min_hand_presence_confidence=min_hand_confidence,
        ))
        self.last_ms = -1

    def __call__(self, frame_bgr, timestamp_ms):
        # o modo VIDEO exige tempo sempre crescente
        timestamp_ms = max(int(timestamp_ms), self.last_ms + 1)
        self.last_ms = timestamp_ms

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # pixels (e não 0-1) pra não depender da proporção da imagem: o NATOPS é 4:3 e a webcam pode ser 16:9
        scale = np.array([w, h], dtype=np.float32)
        points = np.zeros((N_POINTS, 2), dtype=np.float32)

        pose = self.pose.detect_for_video(image, timestamp_ms)
        if not pose.pose_landmarks:
            points[:N_POSE] = np.nan
            return points
        points[:N_POSE] = [(p.x, p.y) for p in pose.pose_landmarks[0]]
        points[:N_POSE] *= scale

        # Quem é a mão esquerda e quem é a direita: a mão fica com o punho da pose que está mais perto.
        # Não usamos o "handedness" do MediaPipe porque ele assume imagem espelhada (selfie) e
        # erraria no NATOPS e em webcam sem espelho.
        result = self.hands.detect_for_video(image, timestamp_ms)
        wrists = points[[LEFT_WRIST, RIGHT_WRIST]]
        taken = set()
        hands = sorted(
            ([(p.x, p.y) for p in hand] for hand in result.hand_landmarks),
            key=lambda hand: np.linalg.norm(wrists - np.array(hand[0]) * scale, axis=1).min(),
        )
        for hand in hands:
            hand = np.array(hand, dtype=np.float32) * scale
            side = int(np.argmin(np.linalg.norm(wrists - hand[0], axis=1)))
            if side in taken:   # as duas detecções caíram no mesmo punho: fica a mais perto
                continue
            taken.add(side)
            points[LEFT_HAND if side == 0 else RIGHT_HAND] = hand
        return points

    def close(self):
        self.pose.close()
        self.hands.close()


def extract_video(path):
    """Pontos em pixels de todos os quadros de um vídeo: [quadros, 75, 2]."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    extractor = LandmarkExtractor()
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(extractor(frame, len(frames) * 1000 / fps))
    finally:
        cap.release()
        extractor.close()
    return np.stack(frames)


class SequenceBuffer:
    """Guarda os pontos dos últimos t quadros (em pixels) e devolve a janela normalizada pro modelo."""

    def __init__(self, t=40):
        self.frames = deque(maxlen=t)

    def add(self, points):
        self.frames.append(points)

    def ready(self):
        return len(self.frames) == self.frames.maxlen

    def window(self):
        """[t, 150], igual a uma linha do X do dataset.npz (antes da padronização)."""
        return normalize(np.stack(self.frames))

    def clear(self):
        self.frames.clear()


class FrameRateLimiter:
    """Deixa passar no máximo `fps` quadros por segundo, pra webcam ficar no ritmo do NATOPS (20 FPS)."""

    def __init__(self, fps=20):
        self.interval_ms = 1000 / fps
        self.next_ms = None

    def __call__(self, t_ms):
        if self.next_ms is not None and t_ms < self.next_ms:
            return False
        # agenda o próximo a partir do horário previsto, pra não ir atrasando aos poucos
        self.next_ms = t_ms + self.interval_ms if self.next_ms is None or t_ms - self.next_ms > self.interval_ms else self.next_ms + self.interval_ms
        return True


def normalize(points):
    """[T, 75, 2] em pixels -> [T, 150] normalizado pelos ombros.

    Em cada quadro, a origem vai pro meio dos ombros e tudo é dividido pela distância entre
    os ombros. Assim não importa onde a pessoa está na imagem nem o quão longe da câmera.
    Quadros sem pose repetem a última pose vista. Mãos não detectadas continuam 0.
    """
    points = np.array(points, dtype=np.float32)
    pose = points[:, :N_POSE]
    missing = np.isnan(pose).any(axis=(1, 2))
    if missing.all():
        return np.zeros((len(points), N_FEATURES), dtype=np.float32)
    # preenche os quadros sem pose com o quadro válido mais próximo (pra trás e, no começo, pra frente)
    valid = np.flatnonzero(~missing)
    nearest = valid[np.clip(np.searchsorted(valid, np.arange(len(points)), side="right") - 1, 0, None)]
    pose[:] = pose[nearest]

    center = (pose[:, LEFT_SHOULDER] + pose[:, RIGHT_SHOULDER]) / 2                       # [T, 2]
    width = np.linalg.norm(pose[:, LEFT_SHOULDER] - pose[:, RIGHT_SHOULDER], axis=1)      # [T]
    width = np.maximum(width, 1e-3)[:, None, None]

    hand_missing = (points[:, N_POSE:] == 0).all(axis=2)                                  # [T, 42]
    out = (points - center[:, None]) / width
    out[:, N_POSE:][hand_missing] = 0
    return out.reshape(len(points), N_FEATURES)
