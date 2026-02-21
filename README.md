# DOWNLOAD THE DATA FROM THE DRIVE LINK
https://drive.google.com/file/d/1ScueYpDTjv6JJr5Z9_cMeAvVhzVQv7Y7/view?usp=sharing

# Sentiment Analysis API (Amazon Reviews)

## 📖 Project Overview

This project is a Machine Learning based Sentiment Analysis system built using Amazon product reviews.

The goal is to classify reviews into:

- Positive
- Negative
- Neutral

The model is trained on real review data and deployed as a FastAPI application for real-time predictions.

## 📊 Dataset

- Dataset: Amazon Reviews
- Original Size: 568,454 reviews
- After Cleaning: 393,675 reviews
- Final Balanced Dataset: 186,856 reviews

### Class Distribution After Balancing:

- Positive: 100,000
- Negative: 57,084
- Neutral: 29,772

## 🧹 Data Preprocessing

The following preprocessing steps were applied:

- Converted text to lowercase
- Removed URLs
- Removed special characters
- Removed extra spaces
- Removed duplicates
- Dropped missing values

Labels were created based on rating score:

- 1–2 → Negative
- 3 → Neutral
- 4–5 → Positive

## ⚖️ Handling Class Imbalance

The dataset was highly imbalanced (mostly positive reviews).

To fix this:

- Downsampled the positive class to 100,000
- Kept all negative and neutral samples
- Used `class_weight='balanced'` in the model

This helped improve recall for minority classes.

## 🧠 Model Used

Model: **SGDClassifier (Linear Model)**  
Loss Function: `log_loss`  
Vectorization: **TF-IDF (Unigrams + Bigrams)**  
Max Features: 15,000  

Why SGD?

- Fast training
- Scales well for large datasets
- Performs well with high-dimensional TF-IDF features
- Suitable for production systems

## 📈 Evaluation Metric

Instead of focusing only on accuracy, we optimized for:

- **Macro F1 Score**
- Per-class Precision & Recall

This ensures the model performs well on all classes, especially negative reviews.

## 🔍 Final Model Performance


## 🚀 API Deployment

The trained model is deployed using **FastAPI**.

### Endpoints:

### 1️⃣ Home
GET `/`

Returns API status.


### 2️⃣ Predict Sentiment
POST `/predict`

Example Request:

```json
{
    "text": "This product is amazing and works perfectly."
}

▶️ How to Run the Project

Install dependencies:

pip install -r requirements.txt

Train the model:

python src/train.py

Start API:

uvicorn app.main:app --reload

Open in browser:

http://127.0.0.1:8000/docs

Or test using Postman.



project/
│
├── Data/
├── models/
├── src/
│   ├── train.py
│   ├── preprocess.py
│   ├── ingest.py
│   ├── predict.py
│
├── app/
│   └── main.py
│
├── requirements.txt
└── README.md
