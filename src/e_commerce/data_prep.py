"""Data loading, text cleaning, chat-template formatting, and 80/10/10 splitting for Bitext."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, PreTrainedTokenizerBase

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are a helpful, polite, and accurate e-commerce customer support assistant. "
    "Assist customers clearly with their orders, payments, refunds, deliveries, and account management."
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize unicode, strip control characters, and collapse redundant whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop missing/empty rows, clean text, and remove duplicate instruction-response pairs."""
    stats: dict[str, int] = {"initial_rows": len(df)}

    df = df.dropna(subset=["instruction", "response"]).copy()
    stats["after_dropna"] = len(df)

    df["instruction"] = df["instruction"].map(clean_text)
    df["response"] = df["response"].map(clean_text)
    df["category"] = df["category"].astype(str).str.strip()
    df["intent"] = df["intent"].astype(str).str.strip()

    df = df[(df["instruction"] != "") & (df["response"] != "")]
    stats["after_empty_filter"] = len(df)

    df = df.drop_duplicates(subset=["instruction", "response"]).reset_index(drop=True)
    stats["after_dedup"] = len(df)
    stats["removed_total"] = stats["initial_rows"] - stats["after_dedup"]
    return df, stats


def build_messages(
    instruction: str,
    response: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build a standard System / User / Assistant conversation list."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]


def apply_qwen_chat_template(
    messages: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    add_generation_prompt: bool = False,
) -> str:
    """Render a conversation using the model tokenizer's chat template."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into 80% train, 10% validation, 10% test stratified by intent."""
    stratify_col = df["intent"] if df["intent"].value_counts().min() >= 10 else None

    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=seed,
        stratify=stratify_col,
    )

    temp_strat = temp_df["intent"] if stratify_col is not None else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_strat,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def format_split_for_sft(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str = SYSTEM_PROMPT,
) -> Dataset:
    """Convert a DataFrame split into a Hugging Face Dataset with messages, text, and token counts."""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        messages = build_messages(row["instruction"], row["response"], system_prompt)
        text = apply_qwen_chat_template(messages, tokenizer, add_generation_prompt=False)
        records.append(
            {
                "category": row["category"],
                "intent": row["intent"],
                "instruction": row["instruction"],
                "response": row["response"],
                "messages": messages,
                "text": text,
            }
        )

    dataset = Dataset.from_list(records)
    texts = [r["text"] for r in records]
    token_lengths = [
        len(ids)
        for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]
    ]
    return dataset.add_column("num_tokens", token_lengths)


def run_preprocessing(
    output_dir: str | Path = "data/processed",
    dataset_name: str = DATASET_NAME,
    model_name: str = MODEL_NAME,
    seed: int = 42,
) -> DatasetDict:
    """Execute the full Étape 1 preprocessing pipeline and save splits to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_ds = load_dataset(dataset_name, split="train")
    raw_df = raw_ds.to_pandas()

    cleaned_df, stats = clean_dataframe(raw_df)
    train_df, val_df, test_df = create_stratified_splits(cleaned_df, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    dataset_dict = DatasetDict(
        {
            "train": format_split_for_sft(train_df, tokenizer),
            "validation": format_split_for_sft(val_df, tokenizer),
            "test": format_split_for_sft(test_df, tokenizer),
        }
    )

    dataset_dict.save_to_disk(str(out_path / "bitext_qwen_splits"))
    for split_name, ds in dataset_dict.items():
        ds.to_json(str(out_path / f"{split_name}.jsonl"), force_ascii=False)

    summary = {
        "cleaning_stats": stats,
        "splits": {name: len(ds) for name, ds in dataset_dict.items()},
        "model_name": model_name,
        "dataset_name": dataset_name,
        "seed": seed,
    }
    (out_path / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return dataset_dict


if __name__ == "__main__":
    splits = run_preprocessing()
    for name, ds in splits.items():
        print(f"{name}: {len(ds)} rows | max tokens: {max(ds['num_tokens'])}")
