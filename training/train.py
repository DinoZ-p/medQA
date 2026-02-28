"""
QLoRA Fine-Tuning Script for Medical QA LLM
Fine-tunes Llama 3.1 8B-Instruct with QLoRA on medical QA datasets.
Uses 2x RTX 3090 GPUs via accelerate DDP.
"""

import csv
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

# Paths
PROJECT_DIR = Path("/workspace/medical-qa-llm")
OUTPUT_DIR = PROJECT_DIR / "output"
DATA_DIR = PROJECT_DIR / "data"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FINAL_ADAPTER_DIR = OUTPUT_DIR / "final_adapter"
LOG_FILE = OUTPUT_DIR / "training_log.csv"

# Model
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MAX_SEQ_LENGTH = 2048

# BitsAndBytes 4-bit config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# LoRA config
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)


class LossLoggerCallback:
    """Callback to log training loss to CSV."""

    def __init__(self, log_path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss", "learning_rate", "epoch"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            with open(self.log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    state.global_step,
                    logs.get("loss", ""),
                    logs.get("learning_rate", ""),
                    logs.get("epoch", ""),
                ])


def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint for auto-resume."""
    if not checkpoint_dir.exists():
        return None
    checkpoints = [d for d in checkpoint_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")]
    if not checkpoints:
        return None
    latest = max(checkpoints, key=lambda x: int(x.name.split("-")[-1]))
    print(f"Found checkpoint: {latest}")
    return str(latest)


def main():
    print("=" * 60)
    print("Medical QA - QLoRA Fine-Tuning")
    print("=" * 60)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = local_rank == 0

    # Load tokenizer
    if is_main:
        print(f"\nLoading tokenizer from {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model in 4-bit
    if is_main:
        print(f"Loading model in 4-bit quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": local_rank},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    # Prepare for QLoRA
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)

    if is_main:
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
              f"({100 * trainable_params / total_params:.2f}%)")

    # Load datasets
    if is_main:
        print(f"\nLoading datasets...")
    train_dataset = load_dataset("json", data_files=str(DATA_DIR / "train.jsonl"), split="train")
    val_dataset = load_dataset("json", data_files=str(DATA_DIR / "val.jsonl"), split="train")

    if is_main:
        print(f"Train: {len(train_dataset)} examples")
        print(f"Val:   {len(val_dataset)} examples")

    # Training arguments (SFTConfig extends TrainingArguments with SFT-specific params)
    training_args = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=200,
        report_to="none",
        max_grad_norm=0.3,
        seed=42,
        ddp_find_unused_parameters=False,
        max_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    # Check for resume
    resume_from = find_latest_checkpoint(CHECKPOINT_DIR)

    # Loss logger
    loss_logger = LossLoggerCallback(LOG_FILE) if is_main else None

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    # Add loss logger callback
    if loss_logger:
        from transformers import TrainerCallback

        class CSVLogCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                loss_logger.on_log(args, state, control, logs, **kwargs)

        trainer.add_callback(CSVLogCallback())

    # Train
    if is_main:
        num_steps = len(train_dataset) // (
            training_args.per_device_train_batch_size
            * training_args.gradient_accumulation_steps
            * max(1, torch.cuda.device_count())
        ) * training_args.num_train_epochs
        print(f"\n{'=' * 60}")
        print(f"Starting training...")
        print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * max(1, torch.cuda.device_count())}")
        print(f"  Estimated total steps: ~{num_steps}")
        print(f"  Epochs: {training_args.num_train_epochs}")
        if resume_from:
            print(f"  Resuming from: {resume_from}")
        print(f"{'=' * 60}\n")

    trainer.train(resume_from_checkpoint=resume_from)

    # Save final adapter
    if is_main:
        print(f"\nSaving final adapter to {FINAL_ADAPTER_DIR}...")
        trainer.save_model(str(FINAL_ADAPTER_DIR))
        tokenizer.save_pretrained(str(FINAL_ADAPTER_DIR))
        print("Training complete!")


if __name__ == "__main__":
    main()
