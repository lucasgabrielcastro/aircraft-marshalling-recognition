# Data augmentation nas sequências de pontos.
# Cada amostra é [T, F], com as coordenadas de cada ponto em sequência (x, y, x, y, ...),
# então a coordenada x do ponto k fica na coluna k * num_coords.
# Só usar no treino, e antes da padronização (média/desvio), porque o espelhamento precisa
# dos pontos centrados nos ombros.
# Mão não detectada = ponto com todas as coordenadas zero. Ela continua zero depois do augmentation.

import torch
from torch.utils.data import Dataset

# pares esquerda/direita dos 33 pontos da pose do MediaPipe (o 0 é o nariz, não tem par)
POSE_MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
                     (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def hand_mirror_pairs(left_start, right_start, num_hand_points=21):
    # troca os pontos da mão esquerda com os da direita
    return [(left_start + i, right_start + i) for i in range(num_hand_points)]


def mirror_permutation(num_points, pairs):
    perm = torch.arange(num_points)
    for a, b in pairs:
        perm[a], perm[b] = b, a
    return perm


def present_mask(x, num_coords):
    # [T, F] com 1 onde o ponto foi detectado e 0 onde está zerado
    T, F = x.shape
    present = x.view(T, F // num_coords, num_coords).abs().sum(dim=2, keepdim=True) > 0
    return present.expand(-1, -1, num_coords).reshape(T, F).float()


def add_noise(x, std=0.01):
    return x + std * torch.randn_like(x)


def random_scale(x, low=0.9, high=1.1):
    # os pontos já estão centralizados nos ombros, então é só multiplicar
    return x * torch.empty(1).uniform_(low, high)


def change_speed(x, num_coords, low=0.8, high=1.25):
    # simula o gesto mais rápido (fator > 1) ou mais devagar (fator < 1), mantendo T quadros
    # interpolação linear entre quadros vizinhos; o que sai da janela repete o primeiro/último quadro
    # se o ponto não foi detectado em um dos dois vizinhos, fica zerado (não inventa mão)
    T = x.size(0)
    present = present_mask(x, num_coords)
    factor = torch.empty(1).uniform_(low, high)
    center = (T - 1) / 2
    positions = (center + (torch.arange(T) - center) * factor).clamp(0, T - 1)
    before = positions.floor().long()
    after = positions.ceil().long()
    w = (positions - before).unsqueeze(1)
    return ((1 - w) * x[before] + w * x[after]) * present[before] * present[after]


def mirror(x, num_coords, permutation):
    # inverte o x e troca esquerda com direita
    T, F = x.shape
    points = x.view(T, F // num_coords, num_coords)[:, permutation].clone()
    points[..., 0] = -points[..., 0]
    return points.view(T, F)


class KeypointAugmentation:
    # label_swap: classes que trocam quando espelha (vire à esquerda <-> vire à direita)
    # no_mirror: classes que não podem ser espelhadas (gesto feito sempre com o mesmo braço)
    # passar None desliga a transformação
    def __init__(self, num_coords, permutation=None, label_swap=None, mirror_p=0.5, no_mirror=(),
                 noise_std=0.01, scale_range=(0.9, 1.1), speed_range=(0.8, 1.25)):
        self.num_coords = num_coords
        self.permutation = permutation
        self.label_swap = label_swap or {}
        self.no_mirror = set(no_mirror)
        self.mirror_p = mirror_p
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.speed_range = speed_range

    def __call__(self, x, y):
        espelhar = torch.rand(1).item() < self.mirror_p
        if self.permutation is not None and espelhar and int(y) not in self.no_mirror:
            x = mirror(x, self.num_coords, self.permutation)
            y = self.label_swap.get(int(y), int(y))
        if self.speed_range is not None:
            x = change_speed(x, self.num_coords, *self.speed_range)
        if self.scale_range is not None:
            x = random_scale(x, *self.scale_range)
        if self.noise_std:
            x = add_noise(x, self.noise_std) * present_mask(x, self.num_coords)
        return x, torch.as_tensor(y)


class AugmentedDataset(Dataset):
    # igual à TensorDataset, mas aplica o augmentation a cada amostra
    # mean/std: padronização feita depois do augmentation (a mesma do treino sem augmentation)
    def __init__(self, x, y, augment, mean=None, std=None):
        self.x, self.y, self.augment = x, y, augment
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.augment(self.x[i], self.y[i])
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x, y
