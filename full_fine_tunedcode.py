import os
import pandas as pd
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from torch.utils.data import Dataset

# ===== CONFIG =====
data_path = r"C:\Users\samal\OneDrive\Desktop\medical-ai-project\data"
model_save_path = r"C:\Users\samal\OneDrive\Desktop\medical-ai-project\models\t5_simplifier"

train_file = os.path.join(data_path, "train_clean.csv")
valid_file = os.path.join(data_path, "valid_clean.csv")
test_file = os.path.join(data_path, "test_clean.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# ===== Check if datasets exist =====
if not (os.path.exists(train_file) and os.path.exists(valid_file) and os.path.exists(test_file)):
    raise FileNotFoundError("❌ Clean CSV files not found. Please run the data generation part first.")
else:
    print("✅ Found existing cleaned datasets. Skipping data generation...")

# ===== Load datasets =====
train_df = pd.read_csv(train_file)
valid_df = pd.read_csv(valid_file)

# ===== HuggingFace Dataset Wrapper =====
class SimplificationDataset(Dataset):
    def __init__(self, dataframe, tokenizer, source_max_len=512, target_max_len=256):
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

# ===== Load SciFive Model Locally if Available =====
print("🔄 Loading SciFive for fine-tuning...")
model_name = "razent/SciFive-base-Pubmed_PMC"

# Look for cached model in default Hugging Face location
hf_cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
local_model_dir = None
for root, dirs, files in os.walk(hf_cache_dir):
    if "razent__SciFive-base-Pubmed_PMC" in root and "pytorch_model.bin" in files:
        local_model_dir = root
        break

if local_model_dir:
    print(f"✅ Found cached model locally at: {local_model_dir}")
    tokenizer = T5Tokenizer.from_pretrained(local_model_dir)
    model = T5ForConditionalGeneration.from_pretrained(local_model_dir).to(device)
else:
    print("⬇️ Downloading SciFive from Hugging Face (first time only)...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)

# ===== Prepare datasets =====
train_dataset = SimplificationDataset(train_df, tokenizer)
valid_dataset = SimplificationDataset(valid_df, tokenizer)

# ===== Training Arguments (no load_best_model_at_end to avoid crash) =====
training_args = TrainingArguments(
    output_dir=model_save_path,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    save_steps=500,
    eval_steps=500,
    do_eval=True,
    logging_dir=os.path.join(model_save_path, "logs"),
    logging_steps=100,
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

# ===== Save Model =====
model.save_pretrained(model_save_path)
tokenizer.save_pretrained(model_save_path)
print(f"✅ Model fine-tuned and saved to {model_save_path}")
