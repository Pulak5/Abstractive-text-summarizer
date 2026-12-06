"""Unit and integration tests for the abstractive summarization pipeline."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from src.api import app, model_manager
from src.evaluate import SummarizationEvaluator
from src.preprocess import PreprocessConfig, TextPreprocessor
from src.summarizer import AbstractiveSummarizer


class DummyTokenizer:
    """Lightweight deterministic word-level tokenizer for offline unit tests."""

    model_max_length = 1024
    pad_token_id = 0

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        return_attention_mask: bool = True,
        return_tensors: str | None = None,
    ) -> dict:
        words = text.split()
        if truncation and max_length is not None:
            words = words[:max_length]
        ids = list(range(1, len(words) + 1))
        if return_tensors == "pt":
            tensor = torch.tensor([ids], dtype=torch.long)
            out = {"input_ids": tensor}
            if return_attention_mask:
                out["attention_mask"] = torch.ones_like(tensor)
            return out
        out = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        return out

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            length = int(token_ids.numel())
        else:
            length = len(token_ids)
        return " ".join(f"tok{i}" for i in range(length))


class DummyModel:
    """Minimal mock Seq2Seq model supporting .to(), .eval(), and .generate()."""

    def __init__(self, model_type: str = "bart") -> None:
        self.config = SimpleNamespace(model_type=model_type)
        self.last_generate_kwargs: dict = {}

    def to(self, device: str) -> "DummyModel":
        return self

    def eval(self) -> "DummyModel":
        return self

    def generate(self, **kwargs) -> torch.Tensor:
        self.last_generate_kwargs = kwargs
        return torch.tensor([[10, 11, 12, 13]], dtype=torch.long)


# ---------------------------------------------------------------------------
# Preprocessing Tests
# ---------------------------------------------------------------------------


def test_clean_text_removes_urls_emails_and_extra_whitespace() -> None:
    prep = TextPreprocessor(PreprocessConfig())
    raw = (
        "Hello\u00a0world! Visit https://example.com/news or email "
        "editor@example.org for\t\tdetails.\n\n\n\nSecond   paragraph."
    )
    cleaned = prep.clean_text(raw)
    assert "https://example.com" not in cleaned
    assert "editor@example.org" not in cleaned
    assert "\t" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Hello world!" in cleaned
    assert "Second paragraph." in cleaned


def test_clean_text_joins_hyphenated_linebreaks() -> None:
    prep = TextPreprocessor()
    raw = "This is a hyphen-\nated word in a PDF."
    assert prep.clean_text(raw) == "This is a hyphenated word in a PDF."


def test_extract_text_from_txt_bytes() -> None:
    prep = TextPreprocessor()
    content = b"First sentence. Second sentence."
    extracted = prep.extract_text_from_file(content, filename="sample.txt")
    assert extracted == "First sentence. Second sentence."


def test_extract_text_from_pdf_mocked() -> None:
    prep = TextPreprocessor()
    fake_page_1 = MagicMock()
    fake_page_1.extract_text.return_value = "Page one text."
    fake_page_2 = MagicMock()
    fake_page_2.extract_text.return_value = "Page two text."
    fake_reader = MagicMock()
    fake_reader.pages = [fake_page_1, fake_page_2]

    with patch("src.preprocess.PdfReader", return_value=fake_reader):
        extracted = prep.extract_text_from_file(b"%PDF-1.4...", filename="doc.pdf")

    assert "Page one text." in extracted
    assert "Page two text." in extracted


def test_unsupported_file_extension_raises() -> None:
    prep = TextPreprocessor()
    with pytest.raises(ValueError, match="Unsupported file extension"):
        prep.extract_text_from_file(b"data", filename="archive.zip")


def test_chunk_text_by_sentences_with_overlap() -> None:
    prep = TextPreprocessor()
    tokenizer = DummyTokenizer()
    sentences = [
        "One two three four.",
        "Five six seven eight.",
        "Nine ten eleven twelve.",
        "Thirteen fourteen fifteen sixteen.",
    ]
    text = " ".join(sentences)
    chunks = prep.chunk_text_by_sentences(
        text, tokenizer=tokenizer, max_tokens=10, overlap_sentences=1
    )
    assert len(chunks) >= 2
    # Adjacent chunks should share overlapping sentence content
    assert "Five six seven eight." in chunks[0]
    assert "Five six seven eight." in chunks[1]


# ---------------------------------------------------------------------------
# Summarizer Tests
# ---------------------------------------------------------------------------


def test_summarizer_single_chunk_cpu_dtype() -> None:
    dummy_tok = DummyTokenizer()
    dummy_model = DummyModel(model_type="bart")

    with (
        patch("src.summarizer.torch.cuda.is_available", return_value=False),
        patch("src.summarizer.AutoTokenizer.from_pretrained", return_value=dummy_tok),
        patch(
            "src.summarizer.AutoModelForSeq2SeqLM.from_pretrained",
            return_value=dummy_model,
        ) as mock_load,
    ):
        summarizer = AbstractiveSummarizer(model_name="sshleifer/distilbart-cnn-12-6")
        assert summarizer.dtype == torch.float32
        mock_load.assert_called_once_with(
            "sshleifer/distilbart-cnn-12-6", dtype=torch.float32
        )

        result = summarizer.summarize("Short article with a single sentence.")
        assert result.num_chunks == 1
        assert result.chunk_summaries == []
        assert result.summary
        assert result.device == "cpu"


def test_summarizer_hierarchical_map_reduce_and_led_attention() -> None:
    dummy_tok = DummyTokenizer()
    dummy_model = DummyModel(model_type="led")

    with (
        patch("src.summarizer.torch.cuda.is_available", return_value=False),
        patch("src.summarizer.AutoTokenizer.from_pretrained", return_value=dummy_tok),
        patch(
            "src.summarizer.AutoModelForSeq2SeqLM.from_pretrained",
            return_value=dummy_model,
        ),
    ):
        summarizer = AbstractiveSummarizer(model_name="allenai/led-base-16384")
        # Force small chunk size to exercise hierarchical map-reduce
        summarizer.configured_max_chunk_tokens = 12

        long_text = " ".join(
            f"Sentence number {i} contains several words for testing." for i in range(12)
        )
        result = summarizer.summarize(long_text, overlap_sentences=1)

        assert result.num_chunks > 1
        assert len(result.chunk_summaries) == result.num_chunks
        assert "global_attention_mask" in dummy_model.last_generate_kwargs


# ---------------------------------------------------------------------------
# Evaluator Tests
# ---------------------------------------------------------------------------


def test_evaluator_computes_rouge_and_operational_metrics() -> None:
    mock_rouge = MagicMock()
    mock_rouge.compute.return_value = {
        "rouge1": 0.45,
        "rouge2": 0.22,
        "rougeL": 0.38,
        "rougeLsum": 0.40,
    }
    with patch("src.evaluate.evaluate.load", return_value=mock_rouge):
        evaluator = SummarizationEvaluator()
        metrics = evaluator.evaluate_predictions(
            predictions=["A short summary."],
            references=["A short reference summary."],
            latencies=[0.5, 1.5],
            compression_ratios=[0.2, 0.4],
        )

    assert metrics["rouge1"] == 45.0
    assert metrics["rouge2"] == 22.0
    assert metrics["rougeL"] == 38.0
    assert metrics["rougeLsum"] == 40.0
    assert metrics["avg_latency_seconds"] == 1.0
    assert metrics["avg_compression_ratio"] == 0.3


# ---------------------------------------------------------------------------
# FastAPI Endpoint Tests
# ---------------------------------------------------------------------------


def test_api_health_and_models() -> None:
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert "registry" in models_resp.json()


def test_api_summarize_text_and_file() -> None:
    dummy_tok = DummyTokenizer()
    dummy_model = DummyModel()

    with (
        patch("src.summarizer.torch.cuda.is_available", return_value=False),
        patch("src.summarizer.AutoTokenizer.from_pretrained", return_value=dummy_tok),
        patch(
            "src.summarizer.AutoModelForSeq2SeqLM.from_pretrained",
            return_value=dummy_model,
        ),
    ):
        model_manager._cache.clear()
        client = TestClient(app)

        resp = client.post(
            "/summarize",
            json={"text": "This is a test article for the REST endpoint."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["num_chunks"] == 1
        assert body["summary"]

        file_resp = client.post(
            "/summarize/file",
            files={"file": ("notes.txt", b"Uploaded document content.", "text/plain")},
        )
        assert file_resp.status_code == 200
        assert file_resp.json()["summary"]

        bad_resp = client.post(
            "/summarize/file",
            files={"file": ("image.png", b"1234", "image/png")},
        )
        assert bad_resp.status_code == 400
