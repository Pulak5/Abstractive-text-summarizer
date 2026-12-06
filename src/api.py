"""FastAPI REST backend for abstractive text and document summarization."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.preprocess import TextPreprocessor
from src.summarizer import AbstractiveSummarizer, load_config

logger = logging.getLogger(__name__)


class SummarizeRequest(BaseModel):
    """JSON payload for raw text summarization."""

    text: str = Field(..., min_length=1, description="Raw input text to summarize.")
    model_name: Optional[str] = Field(
        default=None, description="Hugging Face model identifier."
    )
    num_beams: Optional[int] = Field(default=None, ge=1, le=12)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0, le=10)
    length_penalty: Optional[float] = Field(default=None, ge=0.1, le=5.0)
    min_length: Optional[int] = Field(default=None, ge=1, le=1024)
    max_length: Optional[int] = Field(default=None, ge=5, le=2048)
    early_stopping: Optional[bool] = Field(default=None)
    overlap_sentences: Optional[int] = Field(default=None, ge=0, le=10)


class SummarizationResponse(BaseModel):
    """Structured summarization response returned by REST endpoints."""

    summary: str
    model_name: str
    device: str
    num_chunks: int
    input_words: int
    summary_words: int
    compression_ratio: float
    reduction_percent: float
    latency_seconds: float
    chunk_summaries: list[str] = Field(default_factory=list)


class ModelManager:
    """Thread-safe lazy cache for AbstractiveSummarizer instances."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path
        self.config = load_config(config_path)
        self._lock = threading.Lock()
        self._cache: dict[str, AbstractiveSummarizer] = {}

    @property
    def default_model(self) -> str:
        return self.config.get("models", {}).get(
            "default", "sshleifer/distilbart-cnn-12-6"
        )

    @property
    def max_upload_bytes(self) -> int:
        mb = int(self.config.get("api", {}).get("max_upload_size_mb", 25))
        return mb * 1024 * 1024

    def get_summarizer(self, model_name: Optional[str] = None) -> AbstractiveSummarizer:
        target = model_name or self.default_model
        with self._lock:
            if target not in self._cache:
                logger.info("Initializing summarizer for model '%s'", target)
                self._cache[target] = AbstractiveSummarizer(
                    model_name=target,
                    config_path=self.config_path,
                )
            return self._cache[target]

    def loaded_models(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())


model_manager = ModelManager()
preprocessor = TextPreprocessor()

app = FastAPI(
    title="Abstractive Text Summarizer API",
    description=(
        "REST API for abstractive text and document (.txt/.pdf) summarization "
        "powered by Hugging Face Transformers."
    ),
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health, hardware device, and loaded models."""
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "default_model": model_manager.default_model,
        "loaded_models": model_manager.loaded_models(),
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    """Return the configured Hugging Face model registry."""
    models_cfg = model_manager.config.get("models", {})
    return {
        "default": models_cfg.get("default"),
        "registry": models_cfg.get("registry", {}),
    }


@app.post("/summarize", response_model=SummarizationResponse)
def summarize_text(payload: SummarizeRequest) -> SummarizationResponse:
    """Summarize raw text with optional decoding and chunking overrides."""
    try:
        summarizer = model_manager.get_summarizer(payload.model_name)
        result = summarizer.summarize(
            payload.text,
            overlap_sentences=payload.overlap_sentences,
            num_beams=payload.num_beams,
            no_repeat_ngram_size=payload.no_repeat_ngram_size,
            length_penalty=payload.length_penalty,
            min_length=payload.min_length,
            max_length=payload.max_length,
            early_stopping=payload.early_stopping,
        )
        return SummarizationResponse(**result.to_dict())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error during text summarization")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/summarize/file", response_model=SummarizationResponse)
async def summarize_file(
    file: UploadFile = File(..., description="Document file (.txt, .md, or .pdf)."),
    model_name: Optional[str] = Form(default=None),
    num_beams: Optional[int] = Form(default=None),
    no_repeat_ngram_size: Optional[int] = Form(default=None),
    length_penalty: Optional[float] = Form(default=None),
    min_length: Optional[int] = Form(default=None),
    max_length: Optional[int] = Form(default=None),
    early_stopping: Optional[bool] = Form(default=None),
    overlap_sentences: Optional[int] = Form(default=None),
) -> SummarizationResponse:
    """Extract text from an uploaded .txt/.md/.pdf file and summarize it."""
    filename = file.filename or ""
    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > model_manager.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File exceeds maximum allowed size of "
                f"{model_manager.max_upload_bytes // (1024 * 1024)} MB."
            ),
        )

    try:
        extracted_text = preprocessor.extract_text_from_file(
            raw_bytes, filename=filename
        )
        summarizer = model_manager.get_summarizer(model_name)
        result = summarizer.summarize(
            extracted_text,
            overlap_sentences=overlap_sentences,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            min_length=min_length,
            max_length=max_length,
            early_stopping=early_stopping,
        )
        return SummarizationResponse(**result.to_dict())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error during file summarization")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
