"""Shared LoRA and QLoRA Supervised Fine-Tuning pipeline using PEFT, TRL SFTTrainer, and Early Stopping."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Literal

import torch
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from trl import SFTConfig, SFTTrainer

from e_commerce.data_prep import MODEL_NAME
from e_commerce.model_utils import get_preferred_dtype

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def build_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
) -> LoraConfig:
    """Create a LoRA configuration targeting Qwen2.5 attention projections."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
    )


def build_qlora_bnb_config(compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    """Create a 4-bit NF4 + Double Quantization config for QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def train_sft_adapter(
    mode: Literal["lora", "qlora"] = "lora",
    data_dir: str | Path = "data/processed/bitext_qwen_splits",
    output_dir: str | Path | None = None,
    model_name: str = MODEL_NAME,
    num_train_epochs: int = 10,
    max_length: int = 640,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    early_stopping_patience: int = 2,
    seed: int = 42,
) -> dict:
    """Train a LoRA or QLoRA adapter with SFTTrainer and Early Stopping, then save metrics & adapter."""
    run_dir = Path(output_dir or f"outputs/{mode}")
    checkpoints_dir = run_dir / "checkpoints"
    adapter_dir = run_dir / "adapter"
    run_dir.mkdir(parents=True, exist_ok=True)

    compute_dtype = get_preferred_dtype()
    use_bf16 = compute_dtype == torch.bfloat16
    use_fp16 = compute_dtype == torch.float16

    dataset_dict = load_from_disk(str(data_dir))
    train_ds = dataset_dict["train"]
    val_ds = dataset_dict["validation"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    quant_config = build_qlora_bnb_config(compute_dtype) if mode == "qlora" else None
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=compute_dtype if mode == "lora" else None,
        quantization_config=quant_config,
        device_map="auto",
        use_kernels=False,
    )
    model.config.use_cache = False

    if mode == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_config = build_lora_config(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    sft_config = SFTConfig(
        output_dir=str(checkpoints_dir),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,
        optim="paged_adamw_8bit" if mode == "qlora" else "adamw_torch",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        dataset_text_field="text",
        max_length=max_length,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=1e-4,
            )
        ],
    )

    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed_sec = time.perf_counter() - start_time

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2)
        if torch.cuda.is_available()
        else 0.0
    )

    metrics = {
        "mode": mode,
        "model_name": model_name,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": TARGET_MODULES,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100 * trainable_params / total_params, 4),
        "epochs_configured": num_train_epochs,
        "epochs_completed": round(float(trainer.state.epoch or 0.0), 4),
        "train_runtime_seconds": round(elapsed_sec, 2),
        "train_loss": round(float(train_result.training_loss), 6),
        "best_eval_loss": round(float(trainer.state.best_metric), 6)
        if trainer.state.best_metric is not None
        else None,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "log_history": trainer.state.log_history,
    }

    (run_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoRA or QLoRA adapter on Bitext.")
    parser.add_argument("--mode", choices=["lora", "qlora"], default="lora")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=640)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()

    metrics = train_sft_adapter(
        mode=args.mode,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        early_stopping_patience=args.patience,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
