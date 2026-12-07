"""Model loading, architecture inspection, and baseline generation helpers for Qwen2.5-1.5B-Instruct."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from e_commerce.data_prep import MODEL_NAME, SYSTEM_PROMPT


def get_preferred_dtype() -> torch.dtype:
    """Return bfloat16 if supported on CUDA, otherwise float16 (or float32 on CPU)."""
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_base_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    dtype: torch.dtype | None = None,
    device_map: str = "auto",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load the base causal LM and its tokenizer."""
    chosen_dtype = dtype or get_preferred_dtype()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=chosen_dtype,
        device_map=device_map,
        use_kernels=False,
    )
    return model, tokenizer


def inspect_model_architecture(model: PreTrainedModel) -> dict[str, Any]:
    """Extract parameter counts and key Transformer architectural dimensions."""
    cfg = model.config
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "model_type": getattr(cfg, "model_type", "unknown"),
        "architectures": getattr(cfg, "architectures", []),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "num_attention_heads": getattr(cfg, "num_attention_heads", None),
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
    }


def generate_response(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.3,
    do_sample: bool = True,
) -> str:
    """Generate an assistant response for a single user query using the chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


if __name__ == "__main__":
    model, tokenizer = load_base_model_and_tokenizer()
    stats = inspect_model_architecture(model)
    for k, v in stats.items():
        print(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}")
    if torch.cuda.is_available():
        vram_mb = torch.cuda.memory_allocated() / (1024**2)
        print(f"GPU VRAM allocated: {vram_mb:.1f} MB")
