# Medical QA LLM — QLoRA Fine-Tuned Llama 3.1 8B

Fine-tuning **Meta Llama 3.1 8B-Instruct** for medical question answering using **QLoRA** (4-bit NF4 quantization + LoRA adapters) on 107K medical QA examples.

**HuggingFace Model:** [DinoCU/medical-qa-llama3.1-8b](https://huggingface.co/DinoCU/medical-qa-llama3.1-8b)

---

## Project Overview

This project fine-tunes a large language model to act as a medical assistant, trained on real patient-doctor conversations, medical licensing exam questions, and biomedical research QA.

### Architecture

| Component | Detail |
|-----------|--------|
| Base Model | meta-llama/Llama-3.1-8B-Instruct |
| Fine-Tuning Method | QLoRA (4-bit NF4 + LoRA) |
| LoRA Rank / Alpha | 64 / 128 |
| Target Modules | All linear layers (q, k, v, o, gate, up, down proj) |
| Training Epochs | 3 |
| Effective Batch Size | 32 (2 per device × 8 gradient accumulation steps) |
| Learning Rate | 2e-4 (cosine decay) |
| Optimizer | Paged AdamW 8-bit |
| Precision | BFloat16 |
| Hardware | 2× NVIDIA RTX 3090 (DDP via Accelerate) |
| Training Time | ~28 hours |

### Dataset

| Dataset | Examples | Source |
|---------|----------|--------|
| [ChatDoctor](https://huggingface.co/datasets/avaliev/chat_doctor) | 96,485 | Patient-doctor conversations |
| [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | 10,178 | USMLE medical exam questions |
| [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) | 1,000 | Biomedical research QA |
| **Total** | **107,663** | Train: 101,421 / Val: 5,338 |

---

## Results

### Training Loss

| Metric | Value |
|--------|-------|
| Initial Loss | 3.37 |
| Final Loss | 1.18 |
| Best Loss | 1.13 (step 7,190) |
| Reduction | 65% |

### PubMedQA Benchmark (300 samples)

| Model | Accuracy |
|-------|----------|
| Base Llama 3.1 8B-Instruct | 75.3% |
| Fine-Tuned (this model) | 71.7% |

> The fine-tuned model was optimized for conversational medical responses (90% ChatDoctor data), so it excels at detailed explanations over terse yes/no classification.

---

## Project Structure

```
medical-qa-llm/
├── training/
│   ├── prepare_dataset.py     # Phase 2: Download and format datasets
│   ├── train.py               # Phase 3: QLoRA fine-tuning with TRL/PEFT
│   ├── plot_training.py       # Phase 4: Generate loss curves
│   ├── merge_adapter.py       # Phase 5: Merge LoRA adapter into base model
│   ├── evaluate.py            # Phase 6: PubMedQA benchmark evaluation
│   └── interactive_test.py    # Phase 7: Side-by-side model comparison
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Datasets

```bash
python training/prepare_dataset.py
```

Downloads and formats all three datasets into train/val JSONL files.

### 3. Run Fine-Tuning

```bash
# Multi-GPU with Accelerate
accelerate launch --num_processes 2 training/train.py

# Single GPU
python training/train.py
```

### 4. Plot Training Curves

```bash
python training/plot_training.py
```

### 5. Merge Adapter

```bash
python training/merge_adapter.py
```

### 6. Evaluate on PubMedQA

```bash
python training/evaluate.py
```

### 7. Interactive Testing

```bash
python training/interactive_test.py
```

---

## Load the Model

### Using PEFT (Adapter — memory efficient)

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "DinoCU/medical-qa-llama3.1-8b")
tokenizer = AutoTokenizer.from_pretrained("DinoCU/medical-qa-llama3.1-8b")

messages = [
    {"role": "system", "content": "You are a helpful medical assistant."},
    {"role": "user", "content": "What are the common side effects of metformin?"},
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Key Technologies

- **[Transformers](https://github.com/huggingface/transformers)** — Model loading and generation
- **[PEFT](https://github.com/huggingface/peft)** — LoRA adapter training and merging
- **[TRL](https://github.com/huggingface/trl)** — SFTTrainer for supervised fine-tuning
- **[BitsAndBytes](https://github.com/TimDettmers/bitsandbytes)** — 4-bit NF4 quantization
- **[Accelerate](https://github.com/huggingface/accelerate)** — Multi-GPU DDP training
- **[Datasets](https://github.com/huggingface/datasets)** — Dataset loading and processing

---

## Disclaimer

This model is for **educational and research purposes only** — not for clinical use. Always consult qualified healthcare professionals for medical advice.
