# Abstractive Text Summarizer

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%205.0%2B-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Abstractive Text & Document Summarization** platform supporting **dual execution modes**: **Local PyTorch Inference** (GPU FP16 / CPU FP32, zero API keys required) and **Cloud Inference** via the **Hugging Face Serverless Inference API** (zero local model downloads or GPU required).

Built for both short articles and multi-page documents (`.txt`, `.md`, `.pdf`), the system combines NFKC text normalization, sentence-aware overlapping token chunking, hierarchical map-reduce synthesis, a production **FastAPI** REST service, an interactive **Streamlit** web UI, automated **ROUGE** benchmarking, and **LoRA (PEFT)** fine-tuning.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Text / TXT / MD / PDF"] --> B["TextPreprocessor<br/>(NFKC Cleaning + Sentence-Aware<br/>Overlapping Token Chunking)"]
    B --> C{"Execution Router"}
    C -->|"backend = local"| D["Local PyTorch Engine<br/>(FP16 CUDA / FP32 CPU)"]
    C -->|"backend = cloud"| E["Hugging Face Cloud<br/>Serverless Inference API"]
    D --> F["Hierarchical Map-Reduce<br/>(Recursive Chunk Synthesis)"]
    E --> F
    F --> G["FastAPI REST API<br/>(/summarize, /summarize/file)"]
    F --> H["Streamlit Web UI<br/>(Local, Cloud & API Modes)"]
    F --> I["ROUGE Benchmark<br/>(src.evaluate)"]
```

---

## Supported Models & Trade-offs

| Model ID | Architecture | Context Window | Ideal Use Case | Est. VRAM (FP16) |
| :--- | :--- | :---: | :--- | :---: |
| `sshleifer/distilbart-cnn-12-6` | DistilBART (6-6) | 1,024 tokens | Fast general-purpose & news summarization (default) | ~1.5 GB |
| `facebook/bart-large-cnn` | BART-Large | 1,024 tokens | High-fidelity multi-sentence abstractive summaries | ~2.5 GB |
| `google/pegasus-xsum` | PEGASUS | 512 tokens | Extreme, single-sentence headline-style summarization | ~2.5 GB |
| `allenai/led-base-16384` | Longformer Encoder-Decoder | 16,384 tokens | Long-context reports, papers & contracts (`global_attention_mask`) | ~3.0 GB |

---

## Quantitative Benchmark Results

Evaluated on `abisee/cnn_dailymail` (`3.0.0`, `test` split, `100` samples) using **NVIDIA GeForce RTX 2050 (FP16)**:

| Model | Dataset | Samples | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Avg Latency | Avg Compression Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sshleifer/distilbart-cnn-12-6` | `abisee/cnn_dailymail` (`test`) | 100 | **35.76** | **15.68** | **26.38** | **30.07** | **1.59 s / doc** | **0.1273** (~87.3% word reduction) |

---

## Project Structure

```text
abstractive-text-summarizer/
├── app/
│   └── streamlit_app.py        # Interactive Streamlit UI (Local, Cloud, and FastAPI modes)
├── configs/
│   └── config.yaml             # Model registry, decoding defaults, chunking, eval & inference config
├── src/
│   ├── __init__.py             # Package marker
│   ├── api.py                  # FastAPI REST backend (/health, /models, /summarize, /summarize/file)
│   ├── evaluate.py             # Quantitative ROUGE-1/2/L/Lsum & latency/compression benchmarking
│   ├── finetune.py             # Seq2Seq fine-tuning pipeline with LoRA (PEFT) & Transformers v5+
│   ├── preprocess.py           # NFKC text cleaning, PDF/TXT/MD extraction & overlapping chunking
│   └── summarizer.py           # Dual local/cloud AbstractiveSummarizer & hierarchical map-reduce
├── tests/
│   └── test_pipeline.py        # Offline unit & API integration tests (local + mocked cloud)
├── pyproject.toml              # Pytest configuration (pythonpath = ["."], testpaths = ["tests"])
├── requirements.txt            # Python dependencies (PyTorch, Transformers, FastAPI, Streamlit, HF Hub)
└── README.md                   # Project documentation
```

---

## Getting Started (Clone & Environment Setup)

### 1. Clone the Repository

```bash
git clone https://github.com/Pulak5/abstractive-text-summarizer.git
cd abstractive-text-summarizer
```

### 2. Create a Virtual Environment & Install Dependencies

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Optional: Install CUDA-enabled PyTorch for NVIDIA GPUs (adjust cu121/cu124 for your driver)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install all project dependencies
pip install -r requirements.txt
```

#### Linux / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Optional: Install CUDA-enabled PyTorch for NVIDIA GPUs (Linux)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install all project dependencies
pip install -r requirements.txt
```

---

## How to Run — Mode A: Local Execution (No API Key Required)

In **Local** mode, models run directly on your GPU (FP16) or CPU (FP32) with **no API key**. On the first run, Hugging Face automatically downloads and caches the selected model weights into `~/.cache/huggingface/hub/` (on Windows: `%USERPROFILE%\.cache\huggingface\hub\`). All subsequent runs load from the local cache and work **100% offline**.

### Start the Streamlit Web UI

```bash
streamlit run app/streamlit_app.py
```

Select **Local Engine (PyTorch GPU/CPU)** in the sidebar, choose a model, tune beam-search parameters if desired, and paste text or upload a `.txt`, `.md`, or `.pdf` file.

### Start the FastAPI Backend Service

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger API docs are available at: **http://localhost:8000/docs**

#### Example `curl` Requests (Local Mode)

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Summarize Raw Text:**
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Artificial intelligence has rapidly transformed how organizations process unstructured text data. Modern encoder-decoder Transformer architectures can generate fluent, concise summaries.",
    "model_name": "sshleifer/distilbart-cnn-12-6",
    "backend": "local",
    "num_beams": 4,
    "min_length": 20,
    "max_length": 80
  }'
```

**Summarize an Uploaded Document (`.txt`, `.md`, `.pdf`):**
```bash
curl -X POST http://localhost:8000/summarize/file \
  -F "file=@/path/to/document.pdf" \
  -F "model_name=sshleifer/distilbart-cnn-12-6" \
  -F "backend=local"
```

---

## How to Run — Mode B: Cloud Execution (Hugging Face Inference API)

**Cloud** mode runs summarization on Hugging Face's Serverless Inference API using `huggingface_hub.InferenceClient`. This is ideal for **low-RAM or CPU-only machines** because it requires **zero local model downloads** and **zero local GPU/VRAM**.

### 1. Create a Free Hugging Face Read Token

1. Sign in at [huggingface.co](https://huggingface.co/) and go to **Settings → Access Tokens** ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).
2. Click **Create new token**, select **Read** permissions, and copy the token (`hf_...`).

### 2. Export `HF_TOKEN`

**Windows (PowerShell):**
```powershell
$env:HF_TOKEN="hf_your_token_here"
```

**Linux / macOS (Bash):**
```bash
export HF_TOKEN="hf_your_token_here"
```

### 3. Run in Cloud Mode

- **Streamlit UI:** Run `streamlit run app/streamlit_app.py`, select **Cloud Inference (Hugging Face API)** in the sidebar, and confirm your `HF_TOKEN` (pre-filled from the environment or entered directly into the password-masked field).
- **FastAPI Backend:** Start `uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload` and pass `"backend": "cloud"` in your request:

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your article or document text here...",
    "model_name": "sshleifer/distilbart-cnn-12-6",
    "backend": "cloud"
  }'
```

*(You can also pass `"hf_token": "hf_..."` in the JSON payload or form data if `HF_TOKEN` is not set on the server.)*

---

## Testing, ROUGE Benchmarking & LoRA Fine-Tuning

### Run Automated Unit & Integration Tests (Offline)

```bash
pytest -v
```

### Run Quantitative ROUGE Benchmarking

```bash
python -m src.evaluate \
  --models sshleifer/distilbart-cnn-12-6 \
  --dataset abisee/cnn_dailymail \
  --dataset-config 3.0.0 \
  --text-column article \
  --summary-column highlights \
  --num-samples 100
```

Evaluation results are exported as JSON and CSV reports in `outputs/eval/`.

### Fine-Tune with LoRA (PEFT)

```bash
python -m src.finetune \
  --base-model sshleifer/distilbart-cnn-12-6 \
  --dataset abisee/cnn_dailymail \
  --dataset-config 3.0.0 \
  --text-column article \
  --summary-column highlights \
  --use_lora \
  --num-train-epochs 3 \
  --output-dir outputs/finetuned
```

---

## Practical Applications & Troubleshooting

### Practical Applications
- **Research & Literature Review:** Condense multi-page academic PDFs and technical whitepapers into structured executive abstracts using `allenai/led-base-16384` or hierarchical map-reduce.
- **Meeting & Support Digests:** Summarize long customer support threads, incident postmortems, or meeting transcripts into concise action-oriented briefs.
- **Legal & Compliance Triage:** Extract key obligations and policy highlights from lengthy contracts and regulatory filings before full manual review.
- **Financial & News Briefs:** Generate rapid, length-controlled summaries of earnings calls, market reports, and breaking news articles.

### Troubleshooting
- **GPU Out-of-Memory (VRAM Sizing):** Use `sshleifer/distilbart-cnn-12-6` (~1.5 GB VRAM in FP16) on 4 GB GPUs, reduce `num_beams` to `2`, or switch to **Cloud Inference** (`backend="cloud"`) on CPU-only/low-VRAM systems.
- **Windows Symlink Cache Warning:** Hugging Face Hub may log a notice on Windows when Developer Mode is disabled (`symlinks are not supported`). Caching still works normally; enabling Windows Developer Mode removes the notice and saves disk space.
- **Port Conflicts (`8000` or `8501`):** If a port is already in use, launch FastAPI on another port (`uvicorn src.api:app --port 8001`) or Streamlit on another port (`streamlit run app/streamlit_app.py --server.port 8502`) and update the **FastAPI Base URL** in the Streamlit sidebar.
- **Cloud Rate Limits / Cold Starts (`429` / `503`):** Free Hugging Face Serverless Inference endpoints may occasionally cold-start (`503`) or rate-limit (`429`). Wait a few seconds and retry, or switch to **Local** mode.
