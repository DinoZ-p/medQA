"""
Evaluate base vs fine-tuned model on PubMedQA benchmark.
Uses 300 samples from PubMedQA labeled split.
"""

import json
import os
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

PROJECT_DIR = Path("/workspace/medical-qa-llm")
OUTPUT_DIR = PROJECT_DIR / "output"
ADAPTER_DIR = OUTPUT_DIR / "final_adapter"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
NUM_SAMPLES = 300


def load_model_4bit(model_name, adapter_path=None):
    """Load model in 4-bit for memory-efficient inference."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def format_pubmedqa_prompt(question, context):
    """Format PubMedQA question for the model."""
    ctx_text = " ".join(context) if isinstance(context, list) else str(context)
    return (
        f"Based on the following research context, answer the question with "
        f"yes, no, or maybe.\n\n"
        f"Context: {ctx_text[:1500]}\n\n"
        f"Question: {question}\n\n"
        f"Answer (yes/no/maybe):"
    )


def extract_answer(text):
    """Extract yes/no/maybe from model output."""
    text = text.lower().strip()
    # Check first word
    first_word = text.split()[0] if text.split() else ""
    first_word = re.sub(r'[^a-z]', '', first_word)
    if first_word in ("yes", "no", "maybe"):
        return first_word
    # Check if any keyword appears early
    for answer in ["yes", "no", "maybe"]:
        if answer in text[:50]:
            return answer
    return "unknown"


def evaluate_model(model, tokenizer, dataset, model_name="Model"):
    """Run evaluation on PubMedQA samples."""
    correct = 0
    total = 0
    results = []

    print(f"\nEvaluating {model_name} on {len(dataset)} samples...")
    start_time = time.time()

    for i, sample in enumerate(dataset):
        question = sample["question"]
        context = sample.get("context", {})
        if isinstance(context, dict):
            context = list(context.get("contexts", []))
        gold = sample["final_decision"].lower()

        prompt = format_pubmedqa_prompt(question, context)

        messages = [
            {"role": "system", "content": "You are a medical research assistant. Answer with yes, no, or maybe."},
            {"role": "user", "content": prompt},
        ]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                temperature=0.1,
                do_sample=False,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predicted = extract_answer(response)

        is_correct = predicted == gold
        if is_correct:
            correct += 1
        total += 1

        results.append({
            "question": question[:100],
            "gold": gold,
            "predicted": predicted,
            "correct": is_correct,
            "response": response[:200],
        })

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            acc = correct / total * 100
            print(f"  [{i+1}/{len(dataset)}] Accuracy: {acc:.1f}% ({correct}/{total}) - {elapsed:.0f}s")

    elapsed = time.time() - start_time
    accuracy = correct / total * 100
    print(f"\n{model_name} Results:")
    print(f"  Accuracy: {accuracy:.1f}% ({correct}/{total})")
    print(f"  Time: {elapsed:.0f}s ({elapsed/total:.1f}s/sample)")

    return accuracy, results


def main():
    print("=" * 60)
    print("PubMedQA Evaluation: Base vs Fine-Tuned")
    print("=" * 60)

    # Load PubMedQA
    print(f"\nLoading PubMedQA (labeled split, {NUM_SAMPLES} samples)...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    ds = ds.shuffle(seed=42).select(range(NUM_SAMPLES))
    print(f"Loaded {len(ds)} samples")

    # Evaluate base model
    print(f"\n{'='*60}")
    print("Loading BASE model (Llama 3.1 8B-Instruct)...")
    print(f"{'='*60}")
    base_model, base_tokenizer = load_model_4bit(MODEL_NAME)
    base_acc, base_results = evaluate_model(base_model, base_tokenizer, ds, "Base Llama 3.1 8B")

    # Free memory
    del base_model
    torch.cuda.empty_cache()

    # Evaluate fine-tuned model
    print(f"\n{'='*60}")
    print("Loading FINE-TUNED model (with LoRA adapter)...")
    print(f"{'='*60}")
    ft_model, ft_tokenizer = load_model_4bit(MODEL_NAME, ADAPTER_DIR)
    ft_acc, ft_results = evaluate_model(ft_model, ft_tokenizer, ds, "Fine-Tuned Medical QA")

    del ft_model
    torch.cuda.empty_cache()

    # Save results
    results = {
        "base_accuracy": base_acc,
        "finetuned_accuracy": ft_acc,
        "improvement": ft_acc - base_acc,
        "num_samples": NUM_SAMPLES,
        "base_results": base_results,
        "finetuned_results": ft_results,
    }
    results_path = OUTPUT_DIR / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Dataset:           PubMedQA (labeled, {NUM_SAMPLES} samples)")
    print(f"Base model:        {base_acc:.1f}%")
    print(f"Fine-tuned model:  {ft_acc:.1f}%")
    print(f"Improvement:       +{ft_acc - base_acc:.1f}%")
    print(f"Results saved to:  {results_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
