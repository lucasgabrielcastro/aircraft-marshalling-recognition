# aircraft-marshalling-recognition
Aircraft marshalling signal recognition with deep learning: MediaPipe pose landmarks + temporal models (GRU, Transformer), trained and evaluated on public gesture datasets and our own webcam recordings, with a live webcam demo.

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

### 4. Abrir o notebook

```bash
uv run jupyter lab
```
