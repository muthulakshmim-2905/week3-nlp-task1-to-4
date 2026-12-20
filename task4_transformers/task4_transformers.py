from transformers import AutoTokenizer, pipeline

# Load DistilBERT tokenizer
MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Two sample sentences
sentences = [
    "I love this product. It is amazing!",
    "The customer service was very poor."
]

print("\nDISTILBERT TOKENIZER OUTPUT")

for sentence in sentences:
    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])


# Sentiment Analysis Pipeline
print("\nSENTIMENT ANALYSIS")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "This product is excellent.",
    "I am unhappy with the service.",
    "The delivery was very fast."
]

for sentence in sentiment_sentences:
    print(sentence)
    print(sentiment_pipeline(sentence))


# Named Entity Recognition Pipeline
print("\nNAMED ENTITY RECOGNITION")

ner_pipeline = pipeline(
    "ner",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Google was founded in California.",
    "Elon Musk works with Tesla.",
    "Microsoft is located in the United States."
]

for sentence in ner_sentences:
    print(sentence)
    print(ner_pipeline(sentence))
from transformers import pipeline

sentiment_pipeline = pipeline("sentiment-analysis")

sentences = [
    "This product is excellent.",
    "The service was very bad.",
    "I am happy with the experience."
]

for sentence in sentences:
    print(sentence)
    print(sentiment_pipeline(sentence))

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentences = [
    "This product is excellent.",
    "The service was very bad."
]

for sentence in sentences:
    inputs = tokenizer(sentence, padding=True, truncation=True, return_tensors="pt")
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.tokenize(sentence))
    print("Input IDs:", inputs["input_ids"])
    print("Attention Mask:", inputs["attention_mask"])

# TASK 4: DISTILBERT FINE-TUNING

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

texts = [
    "This product is excellent",
    "I love this service",
    "Very happy with the purchase",
    "The product is amazing",
    "Excellent customer support",
    "This is very good",
    "I am satisfied",
    "The service was wonderful",
    "This product is bad",
    "I hate this service",
    "Very disappointed",
    "Poor quality product",
    "Terrible customer support",
    "This is very bad",
    "I am unhappy",
    "The service was awful"
]

labels = [1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0]

dataset = Dataset.from_dict({
    "text": texts,
    "labels": labels
})

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=64
    )

dataset = dataset.map(tokenize_function, batched=True)
dataset = dataset.train_test_split(test_size=0.25, seed=42)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions)
    }

training_args = TrainingArguments(
    output_dir="./distilbert_results",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=2,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics
)

trainer.train()

results = trainer.evaluate()
print("\nDISTILBERT EVALUATION:")
print(results)

trainer.save_model("./distilbert_sentiment_model")
tokenizer.save_pretrained("./distilbert_sentiment_model")

print("DistilBERT model saved successfully!")