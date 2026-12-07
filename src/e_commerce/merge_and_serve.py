"""Merge the winning LoRA/QLoRA adapter into Qwen2.5-1.5B-Instruct for vLLM serving."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from e_commerce.data_prep import MODEL_NAME


def merge_adapter(
    adapter_dir: str | Path,
    merged_dir: str | Path = "outputs/merged_model",
    model_name: str = MODEL_NAME,
) -> Path:
    """Load base model in FP16/BF16, merge LoRA adapter weights, and save standalone model."""
    out_path = Path(merged_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    merged_model.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))
    print(f"Merged model saved to: {out_path.resolve()}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA/QLoRA adapter for vLLM deployment.")
    parser.add_argument("--adapter-dir", default="outputs/lora/adapter", help="Path to saved adapter")
    parser.add_argument("--output-dir", default="outputs/merged_model", help="Destination for merged model")
    args = parser.parse_args()

    merge_adapter(adapter_dir=args.adapter_dir, merged_dir=args.output_dir)


if __name__ == "__main__":
    main()
