# Abstractive Text Summarization using Hugging Face Transformers

An end-to-end **Abstractive Text Summarization System** built with PyTorch and Hugging Face `transformers` (v5+). It supports raw text as well as `.txt`, `.md`, and `.pdf` documents, handles long documents via **sentence-aware overlapping chunking** and **hierarchical map-reduce summarization**, exposes a **FastAPI** REST backend and an interactive **Streamlit** web UI, and includes **ROUGE benchmarking** and **LoRA/Seq2Seq fine-tuning**.

---

## Supported Models

| Model ID | Context Window | Best For |
| --- | --- | --- |
| `sshleifer/distilbart-cnn-12-6` | 1,024 tokens | Fast, lightweight news & general summarization (default) |
| `facebook/bart-large-cnn` | 1,024 tokens | High-quality multi-sentence abstractive summaries |
| `google/pegasus-xsum` | 512 tokens | Concise, single-sentence extreme summarization |
| `allenai/led-base-16384` | 16,384 tokens | Long documents with Longformer global attention |

---

## Repository Structure

```text
abstractive-text-summarizer/
├── configs/
│   └── config.yaml          # Model registry, decoding, chunking, eval & finetune defaults
├── src/
│   ├── __init__.py
│   ├── preprocess.py        # Text cleaning, .txt/.pdf extraction, sentence-aware chunking
│   ├── summarizer.py        # AbstractiveSummarizer with hierarchical map-reduce
│   ├── evaluate.py          # ROUGE-1/2/L/Lsum, latency, and compression benchmarking
│   ├── finetune.py          # Seq2Seq + optional LoRA (PEFT) fine-tuning script
│   └── api.py               # FastAPI REST backend (/health, /models, /summarize, /summarize/file)
├── app/
│   └── streamlit_app.py     # Interactive Streamlit UI (Local or FastAPI mode)
├── tests/
│   └── test_pipeline.py     # Unit and integration tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Architecture Highlights

1. **Preprocessing (`src/preprocess.py`)**:
   - NFKC Unicode normalization, smart quote/dash standardization, hyphenated line-break repair, optional URL/email removal, and whitespace collapsing.
   - Document text extraction for `.txt`, `.md`, and `.pdf` (via `pypdf`).
   - **Sentence-aware overlapping chunking**: Splits text along sentence boundaries, packs sentences up to the model's safe token budget, and preserves `overlap_sentences` context between adjacent chunks.
2. **Hierarchical Map-Reduce (`src/summarizer.py`)**:
   - Automatically uses `dtype=torch.float16` on CUDA and `torch.float32` on CPU.
   - Automatically sets `global_attention_mask` on token `0` for `allenai/led-base-16384`.
   - For multi-chunk documents, summarizes each chunk independently (Map), concatenates intermediate summaries, and synthesizes a final abstract (Reduce), recursing up to `max_reduce_depth` if needed.
3. **Configurable Beam-Search Decoding**:
   - Supports `num_beams`, `no_repeat_ngram_size`, `length_penalty`, `min_length`, `max_length`, and `early_stopping`.

---

## Installation

```bash
cd abstractive-text-summarizer
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional)* Download NLTK's `punkt_tab` tokenizer if you prefer NLTK sentence segmentation over the built-in offline regex fallback:

```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

---

## Usage

### 1. Python API

```python
from src.summarizer import AbstractiveSummarizer

summarizer = AbstractiveSummarizer(model_name="sshleifer/distilbart-cnn-12-6")
result = summarizer.summarize(
    "Your long article or report text goes here...",
    num_beams=4,
    min_length=40,
    max_length=150,
)

print(result.summary)
print(f"Chunks: {result.num_chunks} | Compression: {result.compression_ratio} | Latency: {result.latency_seconds}s")
```

To summarize a `.txt` or `.pdf` file directly:

```python
result = summarizer.summarize_file("path/to/document.pdf")
```

### 2. FastAPI REST Server

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

- `GET /health` — Service status, active hardware device, and loaded models.
- `GET /models` — Configured model registry.
- `POST /summarize` — Summarize raw text JSON payload.
- `POST /summarize/file` — Upload and summarize a `.txt`, `.md`, or `.pdf` file.

### 3. Streamlit Web UI

```bash
streamlit run app/streamlit_app.py
```

Supports both **Local Pipeline** execution and **FastAPI Backend** mode, with live word/sentence stats, decoding parameter sliders, file upload, and downloadable summaries.

### 4. Quantitative Benchmarking (ROUGE)

```bash
python -m src.evaluate \
  --models sshleifer/distilbart-cnn-12-6 facebook/bart-large-cnn \
  --dataset cnn_dailymail \
  --dataset-config 3.0.0 \
  --split test \
  --num-samples 20 \
  --output-dir outputs/eval
```

Generates `benchmark_results.csv` and `benchmark_results.json` with `ROUGE-1`, `ROUGE-2`, `ROUGE-L`, `ROUGE-Lsum`, average latency, and average compression ratio.

### 5. LoRA / Seq2Seq Fine-Tuning

```bash
python -m src.finetune \
  --base-model sshleifer/distilbart-cnn-12-6 \
  --dataset cnn_dailymail \
  --dataset-config 3.0.0 \
  --max-train-samples 1000 \
  --max-eval-samples 200 \
  --epochs 3 \
  --output-dir outputs/finetuned
```

Pass `--no-lora` to fine-tune full model weights instead of LoRA adapters.

### 6. Running Tests

```bash
pytest -v
```
