import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import joblib

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("Train_fixed.csv")

# -------------------------------
# ENCODE LABELS
# -------------------------------
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['label'])

joblib.dump(label_encoder, "label_encoder.pkl")

# -------------------------------
# CLASS WEIGHTS (🔥 IMPORTANT)
# -------------------------------
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(df['label']),
    y=df['label']
)

class_weights = torch.tensor(class_weights, dtype=torch.float)

# -------------------------------
# SPLIT DATA
# -------------------------------
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'], df['label'], test_size=0.1, random_state=42
)

# -------------------------------
# TOKENIZER
# -------------------------------
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(texts):
    return tokenizer(list(texts), padding=True, truncation=True)

train_encodings = tokenize(train_texts)
val_encodings = tokenize(val_texts)

# -------------------------------
# DATASETS
# -------------------------------
train_dataset = Dataset.from_dict({
    "input_ids": train_encodings["input_ids"],
    "attention_mask": train_encodings["attention_mask"],
    "labels": list(train_labels)
})

val_dataset = Dataset.from_dict({
    "input_ids": val_encodings["input_ids"],
    "attention_mask": val_encodings["attention_mask"],
    "labels": list(val_labels)
})

# -------------------------------
# MODEL
# -------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_encoder.classes_)
)

# -------------------------------
# CUSTOM TRAINER WITH WEIGHTS
# -------------------------------
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(model.device))
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

# -------------------------------
# TRAINING ARGS
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=4,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs"
)

# -------------------------------
# TRAIN
# -------------------------------
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

trainer.train()

# -------------------------------
# SAVE
# -------------------------------
model.save_pretrained("./model/saved_model")
tokenizer.save_pretrained("./model/saved_model")

print("✅ TRAINING COMPLETE!")