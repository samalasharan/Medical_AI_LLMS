import os
import pandas as pd
import torch
from pathlib import Path
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from torch.utils.data import Dataset

# ===== CONFIG =====
data_path = Path(r"C:\Users\samal\Desktop\medical-ai-project\data")  # Use Desktop path to avoid OneDrive issues
model_save_path = Path(r"C:\Users\samal\Desktop\medical-ai-project\models\t5_small_simplifier")

train_file = data_path / "train_clean.csv"
valid_file = data_path / "valid_clean.csv"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# ===== Check if datasets exist =====
if not (train_file.exists() and valid_file.exists()):
    raise FileNotFoundError("❌ Clean CSV files not found. Please run the data generation part first.")
else:
    print("✅ Found existing cleaned datasets. Skipping data generation...")

# ===== Load datasets =====
train_df = pd.read_csv(train_file)
valid_df = pd.read_csv(valid_file)

# ===== Dataset Wrapper =====
class SimplificationDataset(Dataset):
    def __init__(self, dataframe, tokenizer, source_max_len=256, target_max_len=128):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.source_max_len = source_max_len
        self.target_max_len = target_max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src = str(self.data["input_text_clean"].iloc[idx])
        tgt = str(self.data["target_text_clean"].iloc[idx])
        source = self.tokenizer(
            f"simplify: {src}",
            max_length=self.source_max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        target = self.tokenizer(
            tgt,
            max_length=self.target_max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": source["input_ids"].squeeze(),
            "attention_mask": source["attention_mask"].squeeze(),
            "labels": target["input_ids"].squeeze()
        }

# ===== Load T5-small for fine-tuning =====
print("🔄 Loading T5-small for fine-tuning...")
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)

# ===== Freeze encoder except last 2 layers =====
for name, param in model.encoder.named_parameters():
    if "block.6" not in name and "block.7" not in name:  # last 2 layers
        param.requires_grad = False
print("✅ Encoder layers frozen except last 2 layers")

# ===== Prepare datasets =====
train_dataset = SimplificationDataset(train_df, tokenizer)
valid_dataset = SimplificationDataset(valid_df, tokenizer)

# ===== Training Arguments =====
training_args = TrainingArguments(
    output_dir=str(model_save_path),
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    save_steps=50,                # small step to ensure checkpoints
    eval_steps=50,
    do_eval=True,
    logging_dir=str(model_save_path / "logs"),
    logging_steps=10,
    save_total_limit=2,
    fp16=torch.cuda.is_available()
)

# ===== Trainer =====
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset
)

# ===== Start Training =====
print("🚀 Starting fine-tuning...")
trainer.train()

# ===== Explicitly Save Trained Model & Tokenizer =====
model_save_path.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(str(model_save_path))
tokenizer.save_pretrained(str(model_save_path))

print(f"✅ Model and tokenizer fine-tuned and saved to {model_save_path}")
