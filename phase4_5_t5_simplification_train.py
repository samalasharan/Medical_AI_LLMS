import pandas as pd
import random
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from tqdm import tqdm  # progress bar

# ====== CONFIG ======
data_path = r"C:\Users\samal\OneDrive\Desktop\medical-ai-project\data"
model_save_path = r"C:\Users\samal\OneDrive\Desktop\medical-ai-project\models\t5_simplifier"

# Detect device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# ====== STEP 1: Load cleaned datasets ======
train_df = pd.read_csv(f"{data_path}\\train_clean.csv")
valid_df = pd.read_csv(f"{data_path}\\valid_clean.csv")
test_df = pd.read_csv(f"{data_path}\\test_clean.csv")

# ====== STEP 2: Generate synthetic simplified text using Flan-T5 ======
print("🔄 Loading FLAN-T5 for synthetic data generation...")
gen_model_name = "google/flan-t5-small"  # use small for speed
gen_tokenizer = T5Tokenizer.from_pretrained(gen_model_name)
gen_model = T5ForConditionalGeneration.from_pretrained(gen_model_name).to(device)

def simplify_text(text, level="medium"):
    prompt = f"Simplify this biomedical text for the general public with {level} simplification:\n{text}"
    inputs = gen_tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(device)
    outputs = gen_model.generate(**inputs, max_length=256)
    return gen_tokenizer.decode(outputs[0], skip_special_tokens=True)

def create_simplify_dataset(df, sample_size=None):
    data = []
    if sample_size:  # For testing with small subset
        df = df.head(sample_size)
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating simplifications"):
        level = random.choice(["mild", "medium", "strong"])
        simple_text = simplify_text(row["input_text_clean"], level)
        data.append({"abstract": row["input_text_clean"], "simplified": simple_text, "level": level})
    return pd.DataFrame(data)

# For testing quickly, you can set sample_size=50 instead of None
print("⚡ Generating simplified train set...")
train_simplify = create_simplify_dataset(train_df, sample_size=None)
train_simplify.to_csv(f"{data_path}\\train_simplify.csv", index=False)

print("⚡ Generating simplified valid set...")
valid_simplify = create_simplify_dataset(valid_df, sample_size=None)
valid_simplify.to_csv(f"{data_path}\\valid_simplify.csv", index=False)

print("⚡ Generating simplified test set...")
test_simplify = create_simplify_dataset(test_df, sample_size=None)
test_simplify.to_csv(f"{data_path}\\test_simplify.csv", index=False)

print("✅ Synthetic simplification datasets created!")

# ====== STEP 3: Fine-tune SciFive on generated simplification data ======
print("🔄 Loading SciFive for fine-tuning...")
ft_model_name = "razent/SciFive-base-Pubmed"
tokenizer = T5Tokenizer.from_pretrained(ft_model_name)
model = T5ForConditionalGeneration.from_pretrained(ft_model_name).to(device)

class SimplificationDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.data = dataframe
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        source_text = f"simplify: {self.data.iloc[idx]['abstract']} <{self.data.iloc[idx]['level']}>"
        target_text = self.data.iloc[idx]['simplified']

        source = self.tokenizer(
            source_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        target = self.tokenizer(
            target_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": source["input_ids"].squeeze(),
            "attention_mask": source["attention_mask"].squeeze(),
            "labels": target["input_ids"].squeeze()
        }

train_dataset = SimplificationDataset(train_simplify, tokenizer)
valid_dataset = SimplificationDataset(valid_simplify, tokenizer)

training_args = TrainingArguments(
    output_dir=model_save_path,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=1,  # start small for testing
    logging_dir=f"{model_save_path}\\logs",
    logging_steps=50,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    learning_rate=3e-5,
    fp16=torch.cuda.is_available()
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset
)

print("🚀 Starting fine-tuning...")
trainer.train()

# ====== STEP 4: Save model ======
model.save_pretrained(model_save_path)
tokenizer.save_pretrained(model_save_path)
print(f"✅ Fine-tuned model saved at {model_save_path}")
