import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
from pydantic import BaseModel
from collections import Counter
from src.predict import predict_text

app = FastAPI(title="Sentiment Analysis API")

class ReviewRequest(BaseModel):
    text: str

prediction_counter = Counter()

@app.get("/")
def home():
    return {"message": "Sentiment API is running"}

@app.post("/predict")
def predict_sentiment(request: ReviewRequest):
    if not request.text.strip():
        return {"error": "Text cannot be empty"} 
   
    prediction = predict_text(request.text)

    prediction_counter[prediction] += 1

    return {
        "review": request.text,
        "prediction": prediction
    }

@app.get("/stats")
def stats():
    return dict(prediction_counter)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
