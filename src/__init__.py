"""Abstractive Text Summarization package powered by Hugging Face Transformers."""

from src.preprocess import PreprocessConfig, TextPreprocessor
from src.summarizer import (
    AbstractiveSummarizer,
    GenerationConfig,
    SummarizationResult,
    load_config,
)

__version__ = "1.0.0"

__all__ = [
    "AbstractiveSummarizer",
    "GenerationConfig",
    "PreprocessConfig",
    "SummarizationResult",
    "TextPreprocessor",
    "load_config",
    "__version__",
]
