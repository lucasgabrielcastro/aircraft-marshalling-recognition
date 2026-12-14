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

## Como rodar

Funciona em macOS (Apple Silicon), Windows e Linux. O ambiente é gerenciado pelo [uv](https://docs.astral.sh/uv/), que instala o Python 3.12 e as versões exatas das bibliotecas (`uv.lock`).

### Jeito rápido: só a interface

Os pesos dos modelos treinados já estão no repositório (`pesos/`), então dá pra abrir a interface sem baixar o dataset nem rodar o notebook. Com o uv instalado (passo 1 abaixo):

```bash
git clone https://github.com/lucasgabrielcastro/aircraft-marshalling-recognition.git
cd aircraft-marshalling-recognition
git switch feat/interface
uv run python app/app.py
```

O `uv run` cria o ambiente sozinho na primeira vez. Na primeira execução, o app também baixa os modelos do MediaPipe (precisa de internet). Depois, abra **http://127.0.0.1:7860** (detalhes no passo 5).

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

### 4. Rodar o notebook (dataset e treino)

```bash
uv run jupyter lab
```

Abra `notebooks/projeto.ipynb` e rode todas as células (*Run → Run All Cells*). O notebook extrai os pontos (se ainda não foram extraídos), monta o `data/dataset.npz`, treina e compara os modelos e salva os pesos em `pesos/`. Os pesos do MLP, da GRU e da LSTM vão para `pesos/mlp.pt`, `gru.pt` e `lstm.pt`, e o modelo final escolhido pelo notebook (hoje o Transformer) vai para `pesos/final.pt`. Num MacBook com Apple Silicon, o notebook inteiro leva uns 20 minutos.

### 5. Abrir a interface

Compara dois modelos ao vivo: a LSTM (`pesos/lstm.pt`, em laranja) e o Transformer (`pesos/transformer.pt`, em roxo). Os dois arquivos já estão no repositório. Depois de rodar o notebook, o `lstm.pt` é o do seu treino; o notebook não grava um `transformer.pt` separado, mas o Transformer treinado fica no `final.pt`, e dá pra copiar esse arquivo por cima do `transformer.pt`.

```bash
uv run python app/app.py
```

Abra **http://127.0.0.1:7860** no navegador e permita o acesso à câmera. No macOS, na primeira vez, o sistema pede permissão de câmera para o terminal ou o VS Code.

- **Webcam ao vivo:** clique para começar a gravar. A tela mostra a webcam e os pontos do MediaPipe lado a lado, o comando reconhecido por cada modelo e, embaixo, um cartão por gesto com uma animação de como fazer o gesto e as barras de probabilidade dos dois modelos sobrepostas (laranja = LSTM, roxo = Transformer). O cartão escolhido por cada modelo ganha um contorno na cor dele.
- **Enviar vídeo:** envie um vídeo (sem espelho) e clique em *Reconhecer*. Sai a lista de trechos com o comando reconhecido por cada modelo em cada um.

Para reconhecer bem:

- fique a uns 2 metros da câmera, da cintura para cima, com os dois braços inteiros na imagem;
- repita o gesto de forma contínua por alguns segundos, no ritmo das animações (os modelos olham os últimos 2 s);
- a tela é espelhada como um espelho, mas os modelos recebem a imagem sem espelho, como no NATOPS: faça o gesto como ele aparece na animação;
- abaixo de 60% de confiança, ou com a pessoa parada, a interface mostra "Nenhum comando";
- a linha embaixo dos comandos mostra quantos quadros por segundo chegam aos modelos (eles foram treinados a 20).

### Outros scripts

```bash
uv run python scripts/testa_features.py   # confere que a interface monta a mesma janela que o dataset
uv run python scripts/gera_gifs.py        # gera de novo as animações dos gestos em app/gifs/
```
