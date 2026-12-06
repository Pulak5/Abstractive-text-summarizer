"""Text cleaning, document extraction (.txt / .pdf), and sentence-aware chunking."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from pypdf import PdfReader

try:
    import nltk
    from nltk.tokenize import sent_tokenize as _nltk_sent_tokenize
except ImportError:  # pragma: no cover
    nltk = None
    _nltk_sent_tokenize = None


_URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    flags=re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HYPHEN_LINEBREAK_PATTERN = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]+")
_FALLBACK_SENT_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class PreprocessConfig:
    """Configuration options for text cleaning and normalization."""

    normalize_unicode: bool = True
    strip_urls: bool = True
    strip_emails: bool = True
    collapse_whitespace: bool = True
    min_sentence_length: int = 3


class TextPreprocessor:
    """Handles cleaning, document parsing, sentence segmentation, and chunking."""

    SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}
    SUPPORTED_PDF_EXTENSIONS = {".pdf"}

    def __init__(self, config: Optional[PreprocessConfig] = None) -> None:
        self.config = config or PreprocessConfig()

    def clean_text(self, text: str) -> str:
        """Normalize and clean raw text while preserving sentence boundaries."""
        if not text:
            return ""

        cleaned = text

        if self.config.normalize_unicode:
            cleaned = unicodedata.normalize("NFKC", cleaned)

        # Normalize common smart quotes and dashes
        replacements = {
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2013": "-",
            "\u2014": " - ",
            "\u00a0": " ",
        }
        for src, dst in replacements.items():
            cleaned = cleaned.replace(src, dst)

        cleaned = _CONTROL_CHAR_PATTERN.sub("", cleaned)
        cleaned = _HYPHEN_LINEBREAK_PATTERN.sub(r"\1\2", cleaned)

        if self.config.strip_urls:
            cleaned = _URL_PATTERN.sub("", cleaned)

        if self.config.strip_emails:
            cleaned = _EMAIL_PATTERN.sub("", cleaned)

        if self.config.collapse_whitespace:
            cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
            lines = [_MULTI_SPACE_PATTERN.sub(" ", line).strip() for line in cleaned.split("\n")]
            cleaned = "\n".join(lines)
            cleaned = _MULTI_NEWLINE_PATTERN.sub("\n\n", cleaned)

        return cleaned.strip()

    def split_sentences(self, text: str) -> list[str]:
        """Split text into sentences using NLTK if available, else regex fallback."""
        cleaned = text.strip()
        if not cleaned:
            return []

        sentences: list[str]
        if _nltk_sent_tokenize is not None:
            try:
                sentences = _nltk_sent_tokenize(cleaned)
            except LookupError:
                # punkt / punkt_tab data not downloaded locally; use deterministic fallback
                sentences = self._regex_sentence_split(cleaned)
        else:
            sentences = self._regex_sentence_split(cleaned)

        min_len = self.config.min_sentence_length
        return [s.strip() for s in sentences if len(s.strip()) >= min_len]

    @staticmethod
    def _regex_sentence_split(text: str) -> list[str]:
        """Lightweight offline sentence splitter preserving punctuation."""
        paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        sentences: list[str] = []
        for para in paragraphs:
            parts = _FALLBACK_SENT_SPLIT_PATTERN.split(para)
            sentences.extend(parts)
        return sentences

    def extract_text_from_txt(
        self, source: Union[str, Path, bytes, BinaryIO]
    ) -> str:
        """Read and decode text from a .txt/.md file path, bytes, or file-like object."""
        raw_bytes = self._read_bytes(source)
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(encoding)
                return self.clean_text(decoded)
            except UnicodeDecodeError:
                continue
        return self.clean_text(raw_bytes.decode("utf-8", errors="replace"))

    def extract_text_from_pdf(
        self, source: Union[str, Path, bytes, BinaryIO]
    ) -> str:
        """Extract and clean text from a PDF file path, bytes, or file-like object."""
        raw_bytes = self._read_bytes(source)
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
        combined = "\n\n".join(pages)
        return self.clean_text(combined)

    def extract_text_from_file(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename: Optional[str] = None,
    ) -> str:
        """Dispatch document extraction based on file extension (.txt, .md, .pdf)."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            ext = path.suffix.lower()
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
        elif filename:
            ext = Path(filename).suffix.lower()
        else:
            raise ValueError(
                "A filename with extension (.txt, .md, or .pdf) is required when passing bytes or streams."
            )

        if ext in self.SUPPORTED_TEXT_EXTENSIONS:
            return self.extract_text_from_txt(source)
        if ext in self.SUPPORTED_PDF_EXTENSIONS:
            return self.extract_text_from_pdf(source)

        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported extensions: "
            f"{sorted(self.SUPPORTED_TEXT_EXTENSIONS | self.SUPPORTED_PDF_EXTENSIONS)}"
        )

    @staticmethod
    def _read_bytes(source: Union[str, Path, bytes, BinaryIO]) -> bytes:
        if isinstance(source, (str, Path)):
            return Path(source).read_bytes()
        if isinstance(source, (bytes, bytearray)):
            return bytes(source)
        if hasattr(source, "read"):
            data = source.read()
            if isinstance(data, str):
                return data.encode("utf-8")
            return bytes(data)
        raise TypeError(f"Unsupported input source type: {type(source)!r}")

    def chunk_text_by_sentences(
        self,
        text: str,
        tokenizer: Any,
        max_tokens: int,
        overlap_sentences: int = 2,
    ) -> list[str]:
        """Split text into token-bounded chunks with sentence-level overlap.

        Guarantees that no returned chunk exceeds ``max_tokens`` tokens (excluding
        special tokens) and that chunking always makes forward progress.
        """
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences cannot be negative.")

        cleaned = text.strip()
        if not cleaned:
            return []

        sentences = self.split_sentences(cleaned)
        if not sentences:
            sentences = [cleaned]

        # Expand any single sentence that exceeds max_tokens into token-bounded sub-segments
        bounded_sentences: list[str] = []
        for sent in sentences:
            token_ids = self._encode_without_special_tokens(tokenizer, sent)
            if len(token_ids) <= max_tokens:
                bounded_sentences.append(sent)
            else:
                for start in range(0, len(token_ids), max_tokens):
                    sub_ids = token_ids[start : start + max_tokens]
                    decoded = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                    if decoded:
                        bounded_sentences.append(decoded)

        if not bounded_sentences:
            return []

        sent_token_counts = [
            len(self._encode_without_special_tokens(tokenizer, s))
            for s in bounded_sentences
        ]

        chunks: list[str] = []
        idx = 0
        n = len(bounded_sentences)

        while idx < n:
            current_indices: list[int] = []
            current_tokens = 0

            while idx < n:
                sent_tokens = sent_token_counts[idx]
                # Account for a separating space token when joining sentences
                projected = current_tokens + sent_tokens + (1 if current_indices else 0)
                if current_indices and projected > max_tokens:
                    break
                current_indices.append(idx)
                current_tokens = projected
                idx += 1

            chunk_text = " ".join(bounded_sentences[i] for i in current_indices).strip()
            if chunk_text:
                chunks.append(chunk_text)

            if idx >= n:
                break

            if overlap_sentences > 0 and len(current_indices) > 1:
                overlap_count = min(overlap_sentences, len(current_indices) - 1)
                idx = current_indices[-overlap_count]

        return chunks

    @staticmethod
    def _encode_without_special_tokens(tokenizer: Any, text: str) -> list[int]:
        """Encode text to token IDs without adding special tokens."""
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        return list(encoded["input_ids"])

    def compute_text_stats(self, text: str) -> dict[str, int]:
        """Return character, word, and sentence counts for a text."""
        cleaned = text.strip()
        if not cleaned:
            return {"char_count": 0, "word_count": 0, "sentence_count": 0}
        words = cleaned.split()
        sentences = self.split_sentences(cleaned)
        return {
            "char_count": len(cleaned),
            "word_count": len(words),
            "sentence_count": len(sentences),
        }
