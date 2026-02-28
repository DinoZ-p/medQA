"""
Dataset Preparation for Medical QA Fine-Tuning
Downloads PubMedQA, MedQA, and ChatDoctor datasets,
converts them to Llama 3.1 chat format, and saves train/val splits.
"""

import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

DATA_DIR = Path("/workspace/medical-qa-llm/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "You are a helpful and concise medical assistant. Provide accurate, "
    "evidence-based answers to medical questions. Keep responses clear and "
    "conversational, not research-paper style. Always recommend consulting "
    "a healthcare professional for personal medical decisions."
)

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")


def make_message(user_content: str, assistant_content: str) -> dict:
    """Create a single training example in Llama 3.1 chat format."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content.strip()},
            {"role": "assistant", "content": assistant_content.strip()},
        ]
    }


def process_pubmedqa() -> list:
    """Process PubMedQA pqa_labeled split."""
    print("\n[1/3] Loading PubMedQA (pqa_labeled)...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    examples = []
    for row in ds:
        question = row["question"]
        decision = row["final_decision"]
        long_answer = row["long_answer"]
        assistant_text = f"**Answer: {decision}**\n\n{long_answer}"
        examples.append(make_message(question, assistant_text))
    print(f"  PubMedQA: {len(examples)} examples")
    return examples


def process_medqa() -> list:
    """Process MedQA USMLE-style questions."""
    print("\n[2/3] Loading MedQA...")
    examples = []

    try:
        print("  Trying GBaker/MedQA-USMLE-4-options...")
        ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
        for row in ds:
            question_text = row["question"]
            options = row["options"]
            correct_idx = row["answer_idx"]
            correct_answer = row["answer"]

            option_labels = ["A", "B", "C", "D"]
            options_text = "\n".join(
                f"  {label}. {opt}"
                for label, opt in zip(option_labels, options.values())
            )
            user_text = f"{question_text}\n\nOptions:\n{options_text}"
            assistant_text = (
                f"The correct answer is **{correct_idx}. {correct_answer}**.\n\n"
                f"This is a USMLE-style question. {correct_answer} is the most "
                f"appropriate answer based on clinical evidence and medical guidelines."
            )
            examples.append(make_message(user_text, assistant_text))
        print(f"  MedQA (GBaker): {len(examples)} examples")
        return examples
    except Exception as e:
        print(f"  GBaker/MedQA failed: {e}")

    try:
        print("  Trying bigbio/med_qa (med_qa_en_source)...")
        ds = load_dataset("bigbio/med_qa", "med_qa_en_source", split="train")
        for row in ds:
            question_text = row["question"]
            options = row.get("options", [])
            answer = row.get("answer", "")
            if options:
                options_text = "\n".join(
                    f"  {chr(65+i)}. {opt}" for i, opt in enumerate(options)
                )
                user_text = f"{question_text}\n\nOptions:\n{options_text}"
            else:
                user_text = question_text
            assistant_text = f"The correct answer is: {answer}"
            examples.append(make_message(user_text, assistant_text))
        print(f"  MedQA (bigbio): {len(examples)} examples")
        return examples
    except Exception as e:
        print(f"  bigbio/med_qa also failed: {e}")
        print("  WARNING: No MedQA data loaded!")
        return []


def process_chatdoctor() -> list:
    """Process ChatDoctor conversational QA."""
    print("\n[3/3] Loading ChatDoctor...")
    ds = load_dataset("avaliev/chat_doctor", split="train")
    examples = []
    skipped = 0
    for row in ds:
        patient_input = row.get("input", "") or row.get("instruction", "")
        doctor_response = row.get("output", "") or row.get("response", "")

        if not doctor_response or len(doctor_response.strip()) < 20:
            skipped += 1
            continue
        if not patient_input or len(patient_input.strip()) < 5:
            skipped += 1
            continue

        examples.append(make_message(patient_input, doctor_response))
    print(f"  ChatDoctor: {len(examples)} examples (skipped {skipped} short ones)")
    return examples


def compute_stats(examples: list, tok) -> dict:
    """Compute token length statistics."""
    user_lengths = []
    assistant_lengths = []
    total_lengths = []

    for ex in examples:
        msgs = ex["messages"]
        user_msg = msgs[1]["content"]
        asst_msg = msgs[2]["content"]
        full_text = tok.apply_chat_template(msgs, tokenize=False)

        user_lengths.append(len(tok.encode(user_msg)))
        assistant_lengths.append(len(tok.encode(asst_msg)))
        total_lengths.append(len(tok.encode(full_text)))

    return {
        "avg_user_tokens": sum(user_lengths) / len(user_lengths),
        "avg_assistant_tokens": sum(assistant_lengths) / len(assistant_lengths),
        "avg_total_tokens": sum(total_lengths) / len(total_lengths),
        "max_total_tokens": max(total_lengths),
        "min_total_tokens": min(total_lengths),
    }


def main():
    print("=" * 60)
    print("Medical QA Dataset Preparation")
    print("=" * 60)

    pubmedqa_examples = process_pubmedqa()
    medqa_examples = process_medqa()
    chatdoctor_examples = process_chatdoctor()

    all_examples = pubmedqa_examples + medqa_examples + chatdoctor_examples
    print(f"\n{'=' * 60}")
    print(f"TOTAL EXAMPLES: {len(all_examples)}")
    print(f"  PubMedQA:    {len(pubmedqa_examples)}")
    print(f"  MedQA:       {len(medqa_examples)}")
    print(f"  ChatDoctor:  {len(chatdoctor_examples)}")
    print(f"{'=' * 60}")

    random.seed(42)
    random.shuffle(all_examples)

    split_idx = int(len(all_examples) * 0.95)
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]

    print(f"\nTrain set: {len(train_examples)} examples")
    print(f"Val set:   {len(val_examples)} examples")

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"

    for path, data in [(train_path, train_examples), (val_path, val_examples)]:
        with open(path, "w") as f:
            for ex in data:
                f.write(json.dumps(ex) + "\n")
        print(f"Saved {path} ({len(data)} examples)")

    print(f"\n{'=' * 60}")
    print("TOKEN STATISTICS (sampled from full dataset)")
    print(f"{'=' * 60}")

    sample_size = min(5000, len(all_examples))
    sample = random.sample(all_examples, sample_size)
    stats = compute_stats(sample, tokenizer)

    print(f"  Avg user tokens:      {stats['avg_user_tokens']:.1f}")
    print(f"  Avg assistant tokens: {stats['avg_assistant_tokens']:.1f}")
    print(f"  Avg total tokens:     {stats['avg_total_tokens']:.1f}")
    print(f"  Max total tokens:     {stats['max_total_tokens']}")
    print(f"  Min total tokens:     {stats['min_total_tokens']}")
    print(f"\nDone! Files saved to {DATA_DIR}")


if __name__ == "__main__":
    main()
