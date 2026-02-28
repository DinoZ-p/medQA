"""
Interactive comparison: Base vs Fine-Tuned model on medical questions.
"""

import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

PROJECT_DIR = Path("/workspace/medical-qa-llm")
ADAPTER_DIR = PROJECT_DIR / "output" / "final_adapter"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

QUESTIONS = [
    "What are the common side effects of metformin and when should a patient be concerned?",
    "A patient presents with sudden chest pain radiating to the left arm, shortness of breath, and diaphoresis. What is the most likely diagnosis and immediate management?",
    "Explain the mechanism of action of ACE inhibitors in treating hypertension.",
    "What are the key differences between Type 1 and Type 2 diabetes in terms of pathophysiology and treatment?",
]

SYSTEM_PROMPT = "You are a helpful and concise medical assistant. Provide accurate, evidence-based medical information."


def load_model_4bit(model_name, adapter_path=None):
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
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_response(model, tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def main():
    results = []

    # Load base model
    print("=" * 70)
    print("Loading BASE model...")
    print("=" * 70)
    base_model, base_tokenizer = load_model_4bit(MODEL_NAME)

    print("\nGenerating base model responses...")
    base_responses = []
    for i, q in enumerate(QUESTIONS):
        print(f"  Q{i+1}...")
        resp = generate_response(base_model, base_tokenizer, q)
        base_responses.append(resp)

    del base_model
    torch.cuda.empty_cache()

    # Load fine-tuned model
    print("\n" + "=" * 70)
    print("Loading FINE-TUNED model...")
    print("=" * 70)
    ft_model, ft_tokenizer = load_model_4bit(MODEL_NAME, ADAPTER_DIR)

    print("\nGenerating fine-tuned model responses...")
    ft_responses = []
    for i, q in enumerate(QUESTIONS):
        print(f"  Q{i+1}...")
        resp = generate_response(ft_model, ft_tokenizer, q)
        ft_responses.append(resp)

    del ft_model
    torch.cuda.empty_cache()

    # Print comparison
    print("\n" + "=" * 70)
    print("INTERACTIVE TESTING RESULTS")
    print("=" * 70)

    output_lines = []
    for i, q in enumerate(QUESTIONS):
        header = f"\n{'='*70}\nQ{i+1}: {q}\n{'='*70}"
        base_section = f"\n--- BASE MODEL ---\n{base_responses[i]}"
        ft_section = f"\n--- FINE-TUNED MODEL ---\n{ft_responses[i]}"

        print(header)
        print(base_section)
        print(ft_section)

        output_lines.append(header)
        output_lines.append(base_section)
        output_lines.append(ft_section)

    # Save to file
    output_path = PROJECT_DIR / "output" / "interactive_test_results.txt"
    with open(output_path, "w") as f:
        f.write("Medical QA LLM - Interactive Testing Results\n")
        f.write("Base: Llama 3.1 8B-Instruct\n")
        f.write("Fine-tuned: QLoRA on 107K medical QA examples\n")
        f.write("\n".join(output_lines))

    print(f"\n\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
