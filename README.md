# Medical QA LLM

Fine-tuning **Llama 3.1 8B** for medical question answering using **QLoRA** on 107K medical QA examples.

**Model on HuggingFace:** [DinoCU/medical-qa-llama3.1-8b](https://huggingface.co/DinoCU/medical-qa-llama3.1-8b)

---

## What it does

Takes a patient question and generates a detailed, doctor-style response. Trained on real patient-doctor conversations, USMLE exam questions, and biomedical research QA.

---

## Datasets

- [ChatDoctor](https://huggingface.co/datasets/avaliev/chat_doctor) — patient-doctor conversations
- [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) — medical licensing exam questions
- [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) — biomedical research QA

---

## Project Structure

```
├── training/
│   ├── prepare_dataset.py    # download and format datasets
│   ├── train.py              # QLoRA fine-tuning
│   ├── plot_training.py      # training loss visualization
│   ├── merge_adapter.py      # merge LoRA adapter into base model
│   ├── evaluate.py           # PubMedQA benchmark evaluation
│   └── interactive_test.py   # side-by-side model comparison
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
python training/prepare_dataset.py
python training/train.py
```

---

## Load the Model

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", quantization_config=bnb_config, device_map="auto")
model = PeftModel.from_pretrained(base_model, "DinoCU/medical-qa-llama3.1-8b")
tokenizer = AutoTokenizer.from_pretrained("DinoCU/medical-qa-llama3.1-8b")

messages = [
    {"role": "system", "content": "You are a helpful medical assistant."},
    {"role": "user", "content": "What are the common side effects of metformin?"},
]
inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=512)[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

> For educational and research purposes only. Not for clinical use.
