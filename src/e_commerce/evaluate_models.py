"""Comparative evaluation for Base, LoRA, and QLoRA models using BLEU, ROUGE, and BERTScore."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import evaluate
import pandas as pd
import torch
from datasets import load_from_disk
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from e_commerce.data_prep import MODEL_NAME, SYSTEM_PROMPT
from e_commerce.model_utils import get_preferred_dtype


def generate_batch_predictions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    instructions: list[str],
    max_new_tokens: int = 256,
    batch_size: int = 16,
) -> list[str]:
    """Generate deterministic responses for a list of user instructions."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instr},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for instr in instructions
    ]

    predictions: list[str] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        for row_ids in outputs:
            gen_ids = row_ids[prompt_len:]
            predictions.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

    return predictions


def compute_text_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute SacreBLEU, ROUGE-1/2/L, and BERTScore F1."""
    bleu_metric = evaluate.load("sacrebleu")
    rouge_metric = evaluate.load("rouge")
    bertscore_metric = evaluate.load("bertscore")

    bleu_res = bleu_metric.compute(
        predictions=predictions,
        references=[[ref] for ref in references],
    )
    rouge_res = rouge_metric.compute(predictions=predictions, references=references)
    bert_res = bertscore_metric.compute(
        predictions=predictions,
        references=references,
        lang="en",
    )

    return {
        "bleu": round(float(bleu_res["score"]), 4),
        "rouge1": round(float(rouge_res["rouge1"]) * 100, 4),
        "rouge2": round(float(rouge_res["rouge2"]) * 100, 4),
        "rougeL": round(float(rouge_res["rougeL"]) * 100, 4),
        "bertscore_f1": round(float(sum(bert_res["f1"]) / len(bert_res["f1"])) * 100, 4),
    }


def evaluate_all_models(
    data_dir: str | Path = "data/processed/bitext_qwen_splits",
    lora_adapter_dir: str | Path = "outputs/lora/adapter",
    qlora_adapter_dir: str | Path = "outputs/qlora/adapter",
    output_dir: str | Path = "outputs/eval",
    model_name: str = MODEL_NAME,
    num_samples: int = 200,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Evaluate Base, LoRA, and QLoRA models on the test set and export comparison & human-eval files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_ds = load_from_disk(str(data_dir))["test"]
    if num_samples > 0 and num_samples < len(test_ds):
        test_ds = test_ds.shuffle(seed=42).select(range(num_samples))

    instructions = list(test_ds["instruction"])
    references = list(test_ds["response"])
    intents = list(test_ds["intent"])
    categories = list(test_ds["category"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = get_preferred_dtype()

    all_predictions: dict[str, list[str]] = {}
    summary_rows: list[dict[str, Any]] = []

    # 1. Base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    base_preds = generate_batch_predictions(base_model, tokenizer, instructions, batch_size=batch_size)
    all_predictions["base"] = base_preds
    summary_rows.append({"model": "Base (Qwen2.5-1.5B-Instruct)", **compute_text_metrics(base_preds, references)})
    del base_model
    torch.cuda.empty_cache()

    # 2. LoRA model
    if Path(lora_adapter_dir).exists():
        base_for_lora = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto",
            use_kernels=False,
        )
        lora_model = PeftModel.from_pretrained(base_for_lora, str(lora_adapter_dir))
        lora_preds = generate_batch_predictions(lora_model, tokenizer, instructions, batch_size=batch_size)
        all_predictions["lora"] = lora_preds
        summary_rows.append({"model": "LoRA (BF16)", **compute_text_metrics(lora_preds, references)})
        del lora_model, base_for_lora
        torch.cuda.empty_cache()

    # 3. QLoRA model
    if Path(qlora_adapter_dir).exists():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        base_for_qlora = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            use_kernels=False,
        )
        qlora_model = PeftModel.from_pretrained(base_for_qlora, str(qlora_adapter_dir))
        qlora_preds = generate_batch_predictions(qlora_model, tokenizer, instructions, batch_size=batch_size)
        all_predictions["qlora"] = qlora_preds
        summary_rows.append({"model": "QLoRA (4-bit NF4)", **compute_text_metrics(qlora_preds, references)})
        del qlora_model, base_for_qlora
        torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "metrics_comparison.csv", index=False)

    # Save predictions + human evaluation sheet (top 30 samples)
    eval_table = pd.DataFrame(
        {
            "category": categories,
            "intent": intents,
            "instruction": instructions,
            "reference": references,
            **{f"pred_{k}": v for k, v in all_predictions.items()},
        }
    )
    eval_table.to_csv(out_path / "test_predictions.csv", index=False)

    human_df = eval_table.head(30).copy()
    for col in ["relevance_1_5", "accuracy_1_5", "coherence_1_5", "hallucination_yes_no", "notes"]:
        human_df[col] = ""
    human_df.to_csv(out_path / "human_eval_sheet.csv", index=False)

    (out_path / "metrics_comparison.json").write_text(
        json.dumps(summary_rows, indent=2),
        encoding="utf-8",
    )
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base, LoRA, and QLoRA models.")
    parser.add_argument("--num-samples", type=int, default=200, help="0 = full test set (2688)")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    df = evaluate_all_models(num_samples=args.num_samples, batch_size=args.batch_size)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
