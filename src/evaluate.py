"""Quantitative benchmarking with ROUGE, latency, and compression ratio."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import evaluate
import pandas as pd
from datasets import load_dataset

from src.summarizer import AbstractiveSummarizer, load_config

logger = logging.getLogger(__name__)

_COLUMN_CANDIDATES: list[tuple[str, str]] = [
    ("article", "highlights"),
    ("document", "summary"),
    ("text", "summary"),
    ("dialogue", "summary"),
    ("content", "title"),
]


@dataclass
class BenchmarkResult:
    """Aggregated evaluation metrics for a single model."""

    model_name: str
    num_samples: int
    rouge1: float
    rouge2: float
    rougeL: float
    rougeLsum: float
    avg_latency_seconds: float
    avg_compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SummarizationEvaluator:
    """Evaluates abstractive summarization models using ROUGE and runtime metrics."""

    def __init__(self) -> None:
        self.rouge = evaluate.load("rouge")

    @staticmethod
    def _detect_columns(column_names: Sequence[str]) -> tuple[str, str]:
        col_set = set(column_names)
        for text_col, ref_col in _COLUMN_CANDIDATES:
            if text_col in col_set and ref_col in col_set:
                return text_col, ref_col
        raise ValueError(
            f"Could not infer source/reference columns from {list(column_names)}. "
            "Pass --text-column and --summary-column explicitly."
        )

    def evaluate_predictions(
        self,
        predictions: list[str],
        references: list[str],
        latencies: Optional[list[float]] = None,
        compression_ratios: Optional[list[float]] = None,
    ) -> dict[str, float]:
        """Compute ROUGE-1/2/L/Lsum and average operational metrics."""
        if len(predictions) != len(references):
            raise ValueError("predictions and references must have the same length.")
        if not predictions:
            raise ValueError("predictions must not be empty.")

        scores = self.rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True,
        )

        metrics: dict[str, float] = {
            "rouge1": round(float(scores["rouge1"]) * 100.0, 4),
            "rouge2": round(float(scores["rouge2"]) * 100.0, 4),
            "rougeL": round(float(scores["rougeL"]) * 100.0, 4),
            "rougeLsum": round(float(scores["rougeLsum"]) * 100.0, 4),
        }

        if latencies:
            metrics["avg_latency_seconds"] = round(
                sum(latencies) / len(latencies), 4
            )
        else:
            metrics["avg_latency_seconds"] = 0.0

        if compression_ratios:
            metrics["avg_compression_ratio"] = round(
                sum(compression_ratios) / len(compression_ratios), 4
            )
        else:
            metrics["avg_compression_ratio"] = 0.0

        return metrics

    def benchmark_models(
        self,
        model_names: list[str],
        dataset_name: str = "cnn_dailymail",
        dataset_config: Optional[str] = "3.0.0",
        split: str = "test",
        num_samples: int = 20,
        text_column: Optional[str] = None,
        summary_column: Optional[str] = None,
        config_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """Run end-to-end evaluation across one or more Hugging Face models."""
        logger.info(
            "Loading dataset '%s' (config=%s, split=%s, samples=%d)",
            dataset_name,
            dataset_config,
            split,
            num_samples,
        )
        dataset = load_dataset(dataset_name, dataset_config, split=split)
        if num_samples > 0:
            dataset = dataset.select(range(min(num_samples, len(dataset))))

        if text_column and summary_column:
            t_col, s_col = text_column, summary_column
        else:
            t_col, s_col = self._detect_columns(dataset.column_names)

        sources = [str(row[t_col]) for row in dataset]
        references = [str(row[s_col]) for row in dataset]

        results: list[BenchmarkResult] = []
        summarizer: Optional[AbstractiveSummarizer] = None

        for model_name in model_names:
            logger.info("Benchmarking model: %s", model_name)
            if summarizer is None:
                summarizer = AbstractiveSummarizer(
                    model_name=model_name,
                    config_path=config_path,
                )
            else:
                summarizer.switch_model(model_name)

            predictions: list[str] = []
            latencies: list[float] = []
            ratios: list[float] = []

            for doc in sources:
                res = summarizer.summarize(doc)
                predictions.append(res.summary)
                latencies.append(res.latency_seconds)
                ratios.append(res.compression_ratio)

            metrics = self.evaluate_predictions(
                predictions=predictions,
                references=references,
                latencies=latencies,
                compression_ratios=ratios,
            )

            results.append(
                BenchmarkResult(
                    model_name=model_name,
                    num_samples=len(sources),
                    rouge1=metrics["rouge1"],
                    rouge2=metrics["rouge2"],
                    rougeL=metrics["rougeL"],
                    rougeLsum=metrics["rougeLsum"],
                    avg_latency_seconds=metrics["avg_latency_seconds"],
                    avg_compression_ratio=metrics["avg_compression_ratio"],
                )
            )

        df = pd.DataFrame([r.to_dict() for r in results])

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path / "benchmark_results.csv", index=False)
            with (out_path / "benchmark_results.json").open("w", encoding="utf-8") as fh:
                json.dump([r.to_dict() for r in results], fh, indent=2)
            logger.info("Saved benchmark reports to %s", out_path)

        return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark abstractive summarization models with ROUGE."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Hugging Face model IDs to benchmark.",
    )
    parser.add_argument("--dataset", type=str, default=None, help="HF dataset name.")
    parser.add_argument(
        "--dataset-config", type=str, default=None, help="HF dataset config name."
    )
    parser.add_argument("--split", type=str, default=None, help="Dataset split.")
    parser.add_argument(
        "--num-samples", type=int, default=None, help="Number of samples to evaluate."
    )
    parser.add_argument("--text-column", type=str, default=None)
    parser.add_argument("--summary-column", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg.get("evaluation", {})
    registry = cfg.get("models", {}).get("registry", {})

    model_names = args.models or list(registry.keys()) or [
        cfg.get("models", {}).get("default", "sshleifer/distilbart-cnn-12-6")
    ]
    dataset_name = args.dataset or eval_cfg.get("dataset_name", "cnn_dailymail")
    dataset_config = (
        args.dataset_config
        if args.dataset_config is not None
        else eval_cfg.get("dataset_config", "3.0.0")
    )
    split = args.split or eval_cfg.get("split", "test")
    num_samples = (
        args.num_samples
        if args.num_samples is not None
        else int(eval_cfg.get("num_samples", 20))
    )
    output_dir = args.output_dir or eval_cfg.get("output_dir", "outputs/eval")

    evaluator = SummarizationEvaluator()
    df = evaluator.benchmark_models(
        model_names=model_names,
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        split=split,
        num_samples=num_samples,
        text_column=args.text_column,
        summary_column=args.summary_column,
        config_path=args.config,
        output_dir=output_dir,
    )
    print("\n=== Benchmark Summary ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
