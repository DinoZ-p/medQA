"""
Merge LoRA adapter into base model and save full merged model.
"""

import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

PROJECT_DIR = Path("/workspace/medical-qa-llm")
ADAPTER_DIR = PROJECT_DIR / "output" / "final_adapter"
MERGED_DIR = PROJECT_DIR / "output" / "merged_model"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

def main():
    print("=" * 60)
    print("Merging LoRA Adapter into Base Model")
    print("=" * 60)

    # Load tokenizer
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    # Load base model in float16 (not quantized, for clean merge)
    print(f"Loading base model in float16 (this takes ~16GB RAM)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="cpu",
    )

    # Load and merge adapter
    print(f"Loading adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))

    print("Merging adapter weights into base model...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"\nSaving merged model to {MERGED_DIR}...")
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))

    # Print model size
    total_size = sum(f.stat().st_size for f in MERGED_DIR.glob("*") if f.is_file())
    print(f"\nMerged model size: {total_size / 1e9:.2f} GB")
    print(f"Files saved:")
    for f in sorted(MERGED_DIR.iterdir()):
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name}: {size_mb:.1f} MB")

    print(f"\n{'=' * 60}")
    print("Merge complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
