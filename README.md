# aircraft-marshalling-recognition
Aircraft marshalling signal recognition with deep learning: MediaPipe pose landmarks + temporal models (GRU, Transformer), trained and evaluated on public gesture datasets and our own webcam recordings, with a live webcam demo.

## Dataset

### Origem

[NATOPS Aircraft Handling Signals Database](https://github.com/yalesong/natops) (Song, Demirdjian e Davis, MIT, 2011): gestos de balizamento de aeronaves da Marinha americana, gravados em estúdio. São 24 gestos, 20 pessoas e 20 repetições seguidas de cada gesto por pessoa, em vídeo RGB de 320×240 a 20 FPS. O dataset também traz o `segmentation.txt`, marcado à mão, com o quadro de começo e de fim de cada repetição.

### Classes

Usamos 6 gestos, os comandos básicos pra mover a aeronave no chão, e uma classe neutro:

| classe | gesto NATOPS | comando |
|---|---|---|
| Move Ahead | 12 | siga em frente |
| Turn Left | 13 | vire à esquerda |
| Turn Right | 14 | vire à direita |
| Slow Down | 16 | diminua a velocidade |
| Stop | 17 | pare |
| Cut Engine | 24 | corte o motor |
| neutro | — | nenhum comando: pessoa parada, braços abaixados |

### Amostras

Cada amostra é uma janela de **40 quadros (2 s)** com os pontos do corpo e das mãos, `[40, 150]`.

| | janelas | pessoas |
|---|---|---|
| cada gesto | 399 a 400 | 20 |
| neutro | 351 | 20 |
| **total** | **2749** | 20 |

### Divisão

Por **pessoa**, pra que o teste meça o desempenho em gente que o modelo nunca viu (como na demo): 14 pessoas no treino, 3 na validação e 3 no teste, sorteadas com a SEED 42 (`data/split_pessoas.json`).

| conjunto | pessoas | janelas |
|---|---|---|
| treino | 1, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 19, 20 | 1910 |
| validação | 3, 5, 18 | 419 |
| teste | 2, 9, 14 | 420 |

### Pré-processamento

1. **Recorte das repetições:** o `src/natops.py` lê o `segmentation.txt` (descartando as repetições que os autores copiaram pra preencher gravações faltando) e pega uma janela de 40 quadros centrada em cada repetição.
2. **Neutro:** o NATOPS não tem essa classe. Usamos os trechos em que a pessoa fica parada, com os braços abaixados, entre uma repetição e a próxima, achados pela velocidade dos braços (abaixo de 0,02 larguras de ombro por quadro, com pelo menos 8 quadros). O trecho é completado até 40 quadros indo e voltando nele, e sorteamos até 20 por pessoa (algumas pessoas param pouco entre as repetições, por isso o neutro fica com 351 e não 400). O começo dos vídeos **não** entra: ali a pessoa está abaixando os braços da posição inicial, e isso tem tanto movimento quanto um gesto.
3. **Pontos:** o `src/features.py` roda o `PoseLandmarker` e o `HandLandmarker` do MediaPipe em cada quadro e guarda `x, y` de 75 pontos: 33 do corpo, 21 da mão esquerda e 21 da direita. Mão não detectada fica zerada. Cada mão fica com o lado do punho da pose mais perto dela.
4. **Normalização:** em cada quadro, a origem vai pro meio dos ombros e tudo é dividido pela largura dos ombros. Isso tira a posição na imagem, a distância da câmera e a resolução. O mesmo `src/features.py` é usado na interface.
5. **Padronização** (z-score) com média e desvio só do treino, feita no notebook antes do treino.

O passo a passo, com os gráficos, está nas seções 1 a 3 do `notebooks/projeto.ipynb`.

## Resultados

Quatro modelos com a mesma entrada `[40, 150]` e o mesmo laço de treino (Adam, early stopping pela perda de validação): MLP (baseline sem tempo), GRU, LSTM e Transformer encoder. No teste (pessoas 2, 9 e 14, 420 janelas, 60 por classe), numa execução com seed 42:

| modelo | acurácia no teste | F1 macro no teste | F1 macro na validação | parâmetros |
|---|---|---|---|---|
| MLP (baseline) | 95,5% | 0,955 | 0,995 | 776.839 |
| GRU | 98,8% | 0,988 | 0,995 | 108.423 |
| **LSTM (modelo final)** | 98,6% | 0,986 | 1,000 | 144.263 |
| Transformer | 100,0% | 1,000 | 1,000 | 110.727 |
| LSTM + augmentation | 96,0% | 0,960 | 0,964 | 144.263 |

O modelo final é escolhido só pela validação. LSTM e Transformer empatam ali, e o desempate é pela simplicidade: fica a LSTM. O augmentation piorou a LSTM na validação e não entrou no modelo final. A análise completa, as matrizes de confusão e os casos de falha estão nas seções 6 a 8 do notebook.

## Como rodar

Funciona em macOS (Apple Silicon), Windows e Linux. O ambiente é gerenciado pelo [uv](https://docs.astral.sh/uv/), que instala o Python 3.12 e as versões exatas das bibliotecas (`uv.lock`).

### 1. Instalar o uv

- macOS e Linux:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- Windows (PowerShell):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Feche e abra o terminal depois de instalar.

### 2. Clonar o repositório e instalar o ambiente

```bash
git clone https://github.com/lucasgabrielcastro/aircraft-marshalling-recognition.git
cd aircraft-marshalling-recognition
uv sync
```

### 3. Baixar o dataset

```bash
uv run python scripts/download_natops.py
```

Baixa do [NATOPS](https://github.com/yalesong/natops) só os vídeos RGB dos 6 gestos usados (cerca de 240 MB) e o `segmentation.txt`, em `data/natops/`. Se o download parar, é só rodar de novo: os arquivos já baixados são pulados.

Depois, extrair os pontos do MediaPipe de todos os vídeos (uns 40 minutos numa CPU de 16 núcleos; os vídeos já processados são pulados):

```bash
uv run python scripts/extract_landmarks.py --workers 8
```

Salva um `.npy` por vídeo em `data/landmarks/`. O notebook roda esses dois scripts sozinho se faltar algum arquivo, e monta o `data/dataset.npz` a partir deles.

### 4. Abrir o notebook

```bash
uv run jupyter lab
```
