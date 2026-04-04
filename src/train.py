import torch
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
)
import numpy as np
from sklearn.metrics import accuracy_score

MODEL_NAME    = "google/vit-base-patch16-224"
PROCESSED_DIR = "data/processed"

# 1. Chargement du dataset
dataset = load_dataset(
    "imagefolder",
    data_dir=PROCESSED_DIR, 
)
print(dataset)

# 2. Labels — extraits automatiquement par imagefolder
labels    = dataset["train"].features["label"].names
id2label  = {i: name for i, name in enumerate(labels)}
label2id  = {name: i for i, name in id2label.items()}
print(f"{len(labels)} classes détectées")

# 3. Image processor 
image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME, use_fast=True)

def preprocess(batch):
    images = [img.convert("RGB") for img in batch["image"]]
    encoded = image_processor(images=images, return_tensors="pt")
    batch["pixel_values"] = encoded["pixel_values"]
    return batch

dataset = dataset.map(preprocess, batched=True, remove_columns=["image"])
dataset.set_format(type="torch")

# 4. Modèle 
model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# 5. Métrique
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# 6. Training arguments
training_args = TrainingArguments(
    output_dir="models/checkpoints",
    num_train_epochs=10,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    bf16=torch.cuda.is_bf16_supported(),  
    learning_rate=2e-4,                
    warmup_ratio=0.1,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="tensorboard",
)

# 7. Trainer 
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=DefaultDataCollator(),
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.evaluate(dataset["test"])

# 8. Sauvegarde
model.save_pretrained("models/exports/vit_cnfood241")
image_processor.save_pretrained("models/exports/vit_cnfood241")
print("Modèle sauvegardé.")