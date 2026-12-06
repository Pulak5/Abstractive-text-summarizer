"""Seq2Seq fine-tuning script with optional LoRA (PEFT) and transformers v5+ APIs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.summarizer import load_config

logger = logging.getLogger(__name__)


def preprocess_seq2seq_batch(
    examples: dict[str, list[Any]],
    tokenizer: Any,
    text_column: str,
    summary_column: str,
    max_input_length: int,
    max_target_length: int,
) -> dict[str, Any]:
    """Tokenize source documents and target summaries using modern text_target API."""
    model_inputs = tokenizer(
        examples[text_column],
        max_length=max_input_length,
        truncation=True,
        text_target=examples[summary_column],
        max_target_length=max_target_length,
    )
    return model_inputs


def build_compute_metrics(tokenizer: Any):
    """Create a ROUGE evaluation callback compatible with Seq2SeqTrainer."""
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        result = rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )
        return {
            k: round(float(v) * 100.0, 4)
            for k, v in result.items()
            if k in {"rouge1", "rouge2", "rougeL", "rougeLsum"}
        }

    return compute_metrics


def run_finetuning(
    config_path: Optional[str] = None,
    base_model: Optional[str] = None,
    dataset_name: Optional[str] = None,
    dataset_config: Optional[str] = None,
    text_column: str = "article",
    summary_column: str = "highlights",
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    use_lora: Optional[bool] = None,
    output_dir: Optional[str] = None,
    num_train_epochs: Optional[int] = None,
) -> Path:
    """Fine-tune an encoder-decoder Transformer for abstractive summarization."""
    cfg = load_config(config_path)
    ft_cfg = cfg.get("finetune", {})

    model_id = base_model or ft_cfg.get("base_model", "sshleifer/distilbart-cnn-12-6")
    ds_name = dataset_name or ft_cfg.get("dataset_name", "cnn_dailymail")
    ds_config = (
        dataset_config
        if dataset_config is not None
        else ft_cfg.get("dataset_config", "3.0.0")
    )
    out_dir = Path(output_dir or ft_cfg.get("output_dir", "outputs/finetuned"))
    out_dir.mkdir(parents=True, exist_ok=True)

    max_input_len = int(ft_cfg.get("max_input_length", 1024))
    max_target_len = int(ft_cfg.get("max_target_length", 128))
    apply_lora = bool(ft_cfg.get("use_lora", True) if use_lora is None else use_lora)
    epochs = int(
        num_train_epochs
        if num_train_epochs is not None
        else ft_cfg.get("num_train_epochs", 3)
    )

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    logger.info("Loading tokenizer and model '%s' (dtype=%s)", model_id, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype)

    if apply_lora:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=int(ft_cfg.get("lora_r", 16)),
            lora_alpha=int(ft_cfg.get("lora_alpha", 32)),
            lora_dropout=float(ft_cfg.get("lora_dropout", 0.05)),
            target_modules=list(ft_cfg.get("lora_target_modules", ["q_proj", "v_proj"])),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    logger.info("Loading dataset '%s' (%s)", ds_name, ds_config)
    raw_datasets = load_dataset(ds_name, ds_config)
    train_split = raw_datasets["train"]
    eval_split = (
        raw_datasets["validation"]
        if "validation" in raw_datasets
        else raw_datasets["test"]
    )

    if max_train_samples is not None:
        train_split = train_split.select(range(min(max_train_samples, len(train_split))))
    if max_eval_samples is not None:
        eval_split = eval_split.select(range(min(max_eval_samples, len(eval_split))))

    def _tokenize_fn(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return preprocess_seq2seq_batch(
            batch,
            tokenizer=tokenizer,
            text_column=text_column,
            summary_column=summary_column,
            max_input_length=max_input_len,
            max_target_length=max_target_len,
        )

    tokenized_train = train_split.map(
        _tokenize_fn,
        batched=True,
        remove_columns=train_split.column_names,
    )
    tokenized_eval = eval_split.map(
        _tokenize_fn,
        batched=True,
        remove_columns=eval_split.column_names,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(ft_cfg.get("learning_rate", 5e-5)),
        per_device_train_batch_size=int(ft_cfg.get("per_device_train_batch_size", 4)),
        per_device_eval_batch_size=int(ft_cfg.get("per_device_eval_batch_size", 4)),
        weight_decay=float(ft_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(ft_cfg.get("warmup_ratio", 0.1)),
        num_train_epochs=epochs,
        predict_with_generate=True,
        generation_max_length=max_target_len,
        fp16=use_cuda,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        seed=int(ft_cfg.get("seed", 42)),
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(tokenizer),
    )

    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    logger.info("Saved fine-tuned model and tokenizer to %s", out_dir)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Hugging Face Seq2Seq model for summarization."
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--text-column", type=str, default="article")
    parser.add_argument("--summary-column", type=str, default="highlights")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument(
        "--no-lora", action="store_true", help="Disable LoRA and fine-tune full weights."
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run_finetuning(
        config_path=args.config,
        base_model=args.base_model,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        text_column=args.text_column,
        summary_column=args.summary_column,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        use_lora=False if args.no_lora else None,
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
