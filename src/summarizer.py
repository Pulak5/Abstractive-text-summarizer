"""Abstractive summarization engine with hierarchical map-reduce chunking."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import torch
import yaml
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.preprocess import PreprocessConfig, TextPreprocessor

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"

# Fallback model context limits when tokenizer.model_max_length is unset or sentinel
KNOWN_MODEL_MAX_TOKENS: dict[str, int] = {
    "sshleifer/distilbart-cnn-12-6": 1024,
    "facebook/bart-large-cnn": 1024,
    "google/pegasus-xsum": 512,
    "allenai/led-base-16384": 16384,
}


@dataclass
class GenerationConfig:
    """Beam-search decoding parameters for seq2seq generation."""

    num_beams: int = 4
    no_repeat_ngram_size: int = 3
    length_penalty: float = 2.0
    min_length: int = 40
    max_length: int = 160
    early_stopping: bool = True

    def validated(self) -> "GenerationConfig":
        """Return a validated copy ensuring min_length <= max_length and valid ranges."""
        min_len = max(1, int(self.min_length))
        max_len = max(min_len + 1, int(self.max_length))
        return GenerationConfig(
            num_beams=max(1, int(self.num_beams)),
            no_repeat_ngram_size=max(0, int(self.no_repeat_ngram_size)),
            length_penalty=float(self.length_penalty),
            min_length=min_len,
            max_length=max_len,
            early_stopping=bool(self.early_stopping),
        )


@dataclass
class SummarizationResult:
    """Structured output returned by AbstractiveSummarizer."""

    summary: str
    model_name: str
    device: str
    num_chunks: int
    input_words: int
    summary_words: int
    compression_ratio: float
    reduction_percent: float
    latency_seconds: float
    chunk_summaries: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


class AbstractiveSummarizer:
    """End-to-end abstractive summarizer supporting long documents via map-reduce."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        config_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        preprocessor: Optional[TextPreprocessor] = None,
    ) -> None:
        self.config = load_config(config_path)
        models_cfg = self.config.get("models", {})
        self.model_name = model_name or models_cfg.get(
            "default", "sshleifer/distilbart-cnn-12-6"
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        if preprocessor is not None:
            self.preprocessor = preprocessor
        else:
            prep_cfg = self.config.get("preprocessing", {})
            self.preprocessor = TextPreprocessor(
                PreprocessConfig(
                    normalize_unicode=prep_cfg.get("normalize_unicode", True),
                    strip_urls=prep_cfg.get("strip_urls", True),
                    strip_emails=prep_cfg.get("strip_emails", True),
                    collapse_whitespace=prep_cfg.get("collapse_whitespace", True),
                    min_sentence_length=prep_cfg.get("min_sentence_length", 3),
                )
            )

        gen_cfg = self.config.get("generation", {})
        self.default_generation = GenerationConfig(
            num_beams=gen_cfg.get("num_beams", 4),
            no_repeat_ngram_size=gen_cfg.get("no_repeat_ngram_size", 3),
            length_penalty=gen_cfg.get("length_penalty", 2.0),
            min_length=gen_cfg.get("min_length", 40),
            max_length=gen_cfg.get("max_length", 160),
            early_stopping=gen_cfg.get("early_stopping", True),
        ).validated()

        chunk_cfg = self.config.get("chunking", {})
        self.default_overlap_sentences: int = int(chunk_cfg.get("overlap_sentences", 2))
        self.configured_max_chunk_tokens: Optional[int] = chunk_cfg.get(
            "max_chunk_tokens"
        )
        self.max_reduce_depth: int = int(chunk_cfg.get("max_reduce_depth", 3))

        self.tokenizer: Any = None
        self.model: Any = None
        self.max_input_tokens: int = 1024
        self._load_model(self.model_name)

    def _resolve_max_input_tokens(self, model_name: str, tokenizer: Any) -> int:
        registry = self.config.get("models", {}).get("registry", {})
        if model_name in registry and "max_input_tokens" in registry[model_name]:
            return int(registry[model_name]["max_input_tokens"])
        if model_name in KNOWN_MODEL_MAX_TOKENS:
            return KNOWN_MODEL_MAX_TOKENS[model_name]

        tok_max = getattr(tokenizer, "model_max_length", 1024)
        # Hugging Face tokenizers sometimes use huge sentinel ints (e.g., 1e30)
        if not isinstance(tok_max, int) or tok_max <= 0 or tok_max > 65536:
            return 1024
        return tok_max

    def _load_model(self, model_name: str) -> None:
        logger.info(
            "Loading summarization model '%s' on device='%s' (dtype=%s)",
            model_name,
            self.device,
            self.dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.model_name = model_name
        self.max_input_tokens = self._resolve_max_input_tokens(
            model_name, self.tokenizer
        )

    def switch_model(self, model_name: str) -> None:
        """Unload current model and load a new Hugging Face seq2seq model."""
        if model_name == self.model_name and self.model is not None:
            return
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._load_model(model_name)

    def _build_generation_config(
        self, overrides: dict[str, Any]
    ) -> GenerationConfig:
        merged = {
            "num_beams": self.default_generation.num_beams,
            "no_repeat_ngram_size": self.default_generation.no_repeat_ngram_size,
            "length_penalty": self.default_generation.length_penalty,
            "min_length": self.default_generation.min_length,
            "max_length": self.default_generation.max_length,
            "early_stopping": self.default_generation.early_stopping,
        }
        for key in merged:
            if key in overrides and overrides[key] is not None:
                merged[key] = overrides[key]
        return GenerationConfig(**merged).validated()

    def _summarize_single_chunk(self, text: str, gen_cfg: GenerationConfig) -> str:
        """Run seq2seq beam-search generation on a single token-bounded text chunk."""
        inputs = self.tokenizer(
            text,
            max_length=self.max_input_tokens,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        generate_kwargs: dict[str, Any] = {
            "num_beams": gen_cfg.num_beams,
            "no_repeat_ngram_size": gen_cfg.no_repeat_ngram_size,
            "length_penalty": gen_cfg.length_penalty,
            "min_length": gen_cfg.min_length,
            "max_length": gen_cfg.max_length,
            "early_stopping": gen_cfg.early_stopping,
        }

        # Longformer Encoder-Decoder (LED) requires global_attention_mask on token 0
        if getattr(self.model.config, "model_type", "") == "led":
            global_attention_mask = torch.zeros_like(inputs["input_ids"])
            global_attention_mask[:, 0] = 1
            generate_kwargs["global_attention_mask"] = global_attention_mask

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generate_kwargs)

        summary = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return summary.strip()

    def _hierarchical_reduce(
        self,
        texts: list[str],
        gen_cfg: GenerationConfig,
        max_chunk_tokens: int,
        overlap_sentences: int,
        depth: int = 0,
    ) -> tuple[str, list[str]]:
        """Map-reduce summarization with recursive reduction for very long documents."""
        chunk_summaries = [self._summarize_single_chunk(chunk, gen_cfg) for chunk in texts]
        combined = "\n\n".join(s for s in chunk_summaries if s)

        if not combined:
            return "", chunk_summaries

        combined_tokens = len(
            self.preprocessor._encode_without_special_tokens(self.tokenizer, combined)
        )
        if combined_tokens <= max_chunk_tokens:
            final_summary = self._summarize_single_chunk(combined, gen_cfg)
            return final_summary, chunk_summaries

        if depth >= self.max_reduce_depth:
            logger.warning(
                "Reached max_reduce_depth=%d; performing final truncated reduce.",
                self.max_reduce_depth,
            )
            final_summary = self._summarize_single_chunk(combined, gen_cfg)
            return final_summary, chunk_summaries

        next_chunks = self.preprocessor.chunk_text_by_sentences(
            combined,
            tokenizer=self.tokenizer,
            max_tokens=max_chunk_tokens,
            overlap_sentences=overlap_sentences,
        )
        if len(next_chunks) <= 1:
            final_summary = self._summarize_single_chunk(combined, gen_cfg)
            return final_summary, chunk_summaries

        reduced_summary, _ = self._hierarchical_reduce(
            next_chunks,
            gen_cfg=gen_cfg,
            max_chunk_tokens=max_chunk_tokens,
            overlap_sentences=overlap_sentences,
            depth=depth + 1,
        )
        return reduced_summary, chunk_summaries

    def summarize(
        self,
        text: str,
        overlap_sentences: Optional[int] = None,
        **generation_overrides: Any,
    ) -> SummarizationResult:
        """Clean, chunk (if needed), and summarize input text."""
        cleaned = self.preprocessor.clean_text(text)
        if not cleaned:
            raise ValueError("Input text is empty after preprocessing.")

        start_time = time.perf_counter()
        gen_cfg = self._build_generation_config(generation_overrides)
        overlap = (
            self.default_overlap_sentences
            if overlap_sentences is None
            else int(overlap_sentences)
        )

        # Leave a 16-token safety margin for BOS/EOS special tokens
        safe_max_tokens = max(64, self.max_input_tokens - 16)
        if self.configured_max_chunk_tokens is not None:
            safe_max_tokens = min(safe_max_tokens, int(self.configured_max_chunk_tokens))

        chunks = self.preprocessor.chunk_text_by_sentences(
            cleaned,
            tokenizer=self.tokenizer,
            max_tokens=safe_max_tokens,
            overlap_sentences=overlap,
        )
        if not chunks:
            chunks = [cleaned]

        if len(chunks) == 1:
            final_summary = self._summarize_single_chunk(chunks[0], gen_cfg)
            chunk_summaries: list[str] = []
        else:
            final_summary, chunk_summaries = self._hierarchical_reduce(
                chunks,
                gen_cfg=gen_cfg,
                max_chunk_tokens=safe_max_tokens,
                overlap_sentences=overlap,
                depth=0,
            )

        latency = time.perf_counter() - start_time
        input_words = len(cleaned.split())
        summary_words = len(final_summary.split())
        compression_ratio = round(summary_words / max(input_words, 1), 4)
        reduction_percent = round((1.0 - compression_ratio) * 100.0, 2)

        return SummarizationResult(
            summary=final_summary,
            model_name=self.model_name,
            device=self.device,
            num_chunks=len(chunks),
            input_words=input_words,
            summary_words=summary_words,
            compression_ratio=compression_ratio,
            reduction_percent=reduction_percent,
            latency_seconds=round(latency, 4),
            chunk_summaries=chunk_summaries,
        )

    def summarize_file(
        self,
        file_path: Union[str, Path],
        overlap_sentences: Optional[int] = None,
        **generation_overrides: Any,
    ) -> SummarizationResult:
        """Extract text from a .txt, .md, or .pdf file and summarize it."""
        text = self.preprocessor.extract_text_from_file(file_path)
        return self.summarize(
            text,
            overlap_sentences=overlap_sentences,
            **generation_overrides,
        )
