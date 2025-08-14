import os
from pathlib import Path
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# ===== CONFIG =====
model_path = Path(r"C:\Users\samal\OneDrive\Desktop\medical-ai-project\models\t5_small_simplifier")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== CHECK REQUIRED FILES =====
required_files = ["pytorch_model.bin", "config.json", "spiece.model", "tokenizer_config.json"]
missing_files = [f for f in required_files if not (model_path / f).exists()]

if missing_files:
    raise FileNotFoundError(f"Missing required files in model folder: {missing_files}")

print("✅ All required files found. Loading model...")

# ===== LOAD TOKENIZER & MODEL =====
tokenizer = T5Tokenizer.from_pretrained(str(model_path), local_files_only=True)
model = T5ForConditionalGeneration.from_pretrained(str(model_path), local_files_only=True).to(device)

print("✅ Model and tokenizer loaded successfully!")

# ===== SAMPLE INPUTS =====
sample_texts = [
    "Patient presents with acute myocardial infarction and requires immediate intervention.",
    "Administer 500mg of Paracetamol every 8 hours for fever control.",
    "The patient has a history of diabetes and hypertension, monitor blood glucose regularly."
]

# ===== GENERATE SIMPLIFIED TEXT =====
print("\n🩺 Generating simplified medical texts...\n")
for i, text in enumerate(sample_texts, 1):
    input_text = "simplify: " + text  # Keep prefix if used during training
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)

    outputs = model.generate(
        **inputs,
        max_length=150,
        num_beams=4,
        early_stopping=True,
        length_penalty=1.0,
        no_repeat_ngram_size=2
    )

    simplified_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"Original {i}: {text}")
    print(f"Simplified {i}: {simplified_text}\n{'-'*60}\n")

print("✅ Phase 6 testing completed!")
