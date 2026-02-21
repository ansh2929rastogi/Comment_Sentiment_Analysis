import joblib
import os

# Resolve project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load model artifacts once at startup
model = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.pkl"))
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_text(text: str) -> str:
    """
    Takes raw text input and returns predicted sentiment label.
    """
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    return prediction