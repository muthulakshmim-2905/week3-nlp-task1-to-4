from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load model only once
classifier = pipeline(
    "text-classification",
    model="./distilbert_sentiment_model",
    tokenizer="./distilbert_sentiment_model"
)

class PredictionRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: PredictionRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    result = classifier(request.text)[0]

    return {
        "label": result["label"],
        "confidence": result["score"]
    }