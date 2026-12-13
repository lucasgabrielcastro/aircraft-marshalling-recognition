# Transformer encoder para classificar os gestos.
# Entrada: [N, T, F] (T = 40 quadros, F = coordenadas dos pontos), saída: [N, num_classes]

import math

import torch
import torch.nn as nn


def attention(q, k, v, mask=None):
    # q: [..., T_q, d_k], k: [..., T_k, d_k], v: [..., T_k, d_v]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # [..., T_q, T_k]
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        N, T, d_model = x.shape
        x = x.view(N, T, self.num_heads, d_model // self.num_heads)   # [N, T, h, d_k]
        return x.transpose(1, 2)                                       # [N, h, T, d_k]

    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.q_proj(query))
        k = self.split_heads(self.k_proj(key))
        v = self.split_heads(self.v_proj(value))

        out, self.weights = attention(q, k, v, mask)   # guarda os pesos pra plotar depois
        out = out.transpose(1, 2).flatten(2)           # [N, T_q, d_model]
        return self.out_proj(out)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length):
        super().__init__()
        positions = torch.arange(max_length).unsqueeze(1)                   # [max_length, 1]
        frequencies = 10000 ** (-torch.arange(0, d_model, 2) / d_model)    # [d_model / 2]
        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("encoding", encoding)

    def forward(self, x):
        return x + self.encoding[:x.size(1)]


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        y = self.norm1(x)
        x = x + self.dropout(self.attention(y, y, y, mask))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class GestureTransformer(nn.Module):
    # pooling="cls": classifica pelo token [CLS] colocado no início da janela
    # pooling="mean": classifica pela média dos quadros
    def __init__(self, num_inputs, num_classes, d_model=64, num_heads=4, num_layers=3, d_ff=128,
                 dropout=0.1, max_length=40, pooling="cls"):
        super().__init__()
        assert pooling in ("cls", "mean")
        self.pooling = pooling
        # guardado no checkpoint pra conseguir montar o mesmo modelo na interface
        self.config = {"d_model": d_model, "num_heads": num_heads, "num_layers": num_layers, "d_ff": d_ff,
                       "dropout": dropout, "pooling": pooling}
        self.input_proj = nn.Linear(num_inputs, d_model)
        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)
            max_length += 1   # +1 posição por causa do [CLS]
        self.positional_encoding = PositionalEncoding(d_model, max_length)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_proj(x)                                # [N, T, d_model]
        if self.pooling == "cls":
            cls = self.cls_token.expand(x.size(0), -1, -1)    # [N, 1, d_model]
            x = torch.cat([cls, x], dim=1)                    # [N, T + 1, d_model]
        x = self.dropout(self.positional_encoding(x))
        for block in self.blocks:
            x = block(x)   # sem máscara, todas as janelas têm o mesmo tamanho
        x = self.norm(x)
        x = x[:, 0] if self.pooling == "cls" else x.mean(dim=1)
        return self.fc(x)

    def attention_weights(self):
        # pesos de atenção da última chamada, um [N, h, T, T] por bloco
        return [block.attention.weights for block in self.blocks]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def load_transformer(path, device="cpu"):
    # carrega o checkpoint salvo no notebook (pesos/final.pt) -> (modelo em eval, checkpoint)
    # o checkpoint tem: tipo, state_dict, T, F, classes, mean, std e config
    ckpt = torch.load(path, map_location=device, weights_only=True)
    assert ckpt["tipo"] == "transformer", f"esse checkpoint é de um modelo {ckpt['tipo']}"
    model = GestureTransformer(ckpt["F"], len(ckpt["classes"]), max_length=ckpt["T"], **ckpt.get("config", {}))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def predict_window(model, ckpt, window):
    # window: [T, F] com os pontos do features.py (normalizados pelos ombros, ainda sem padronizar)
    # devolve as probabilidades de cada classe, na ordem de ckpt["classes"]
    device = next(model.parameters()).device
    x = torch.as_tensor(window, dtype=torch.float32)
    assert x.shape == (ckpt["T"], ckpt["F"]), f"esperado [{ckpt['T']}, {ckpt['F']}], veio {list(x.shape)}"
    x = (x - ckpt["mean"]) / ckpt["std"]   # mesma padronização do treino
    with torch.no_grad():
        return model(x.unsqueeze(0).to(device))[0].softmax(dim=0).cpu()
