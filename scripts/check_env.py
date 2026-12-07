"""Verify the local ML/LLM environment for the E-Commerce Support AI project."""

import importlib
import sys


def main() -> None:
    print(f"Python: {sys.version}")

    import torch

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {device_name} ({vram_gb:.2f} GB VRAM)")
        print(f"CUDA version (PyTorch): {torch.version.cuda}")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

    packages = [
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "trl",
        "bitsandbytes",
        "evaluate",
        "rouge_score",
        "sacrebleu",
        "bert_score",
        "nltk",
        "fastapi",
        "openai",
    ]
    print("\nInstalled packages:")
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg}: {version}")
        except Exception as exc:
            print(f"  [FAIL] {pkg}: {exc}")


if __name__ == "__main__":
    main()
