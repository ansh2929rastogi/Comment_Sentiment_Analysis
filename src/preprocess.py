import pandas as pd
import re
import os

# TEXT CLEANING AND PREPROCESSING FOR NEXT STEPS
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Labellling the dataset scoring for better classification
def label_score(score):
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

def preprocess(df):
    df = df[['Text', 'Score']].copy()
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)    

    df['clean_text'] = df['Text'].apply(clean_text)
    df['label'] = df['Score'].apply(label_score)
    return df[['clean_text', 'label']]

 # Shape after cleaning: (393675, 2)

# Class distribution:
# label positive 306819 
# negative 57084
# neutral 29772
# 30 percent of the data set is reduced

#But the Data set is Heavily Imbalenced right now It would get 78% accuracy.

# But it would completely fail for:
# Negative reviews (critical business signal)
# Neutral reviews
# So we will optimize for:
# Macro F1 Score
# Per-class Precision & Recall

# Now for Developement
# For development:
# Downsample positive class to ~100k
# Keep all negative + neutral
# Use class_weight='balanced'
def balance_dataset(df):
    positive = df[df['label'] == 'positive'].sample(80000, random_state=42)
    negative = df[df['label'] == 'negative']
    neutral = df[df['label'] == 'neutral']

    balanced_df = pd.concat([positive, negative, neutral])
    return balanced_df.sample(frac=1, random_state=42)


# Checking the data after cleaning and preprocessing it
if __name__ == "__main__":
    from ingest import load_data

    # Use the load_data function which now handles relative paths robustly
    df = load_data("Data/Reviews.csv")

    df = preprocess(df)

    print("\nShape after cleaning:", df.shape)
    print("\nClass distribution before balancing:")
    print(df['label'].value_counts())

    df = balance_dataset(df)

    print("\nClass distribution AFTER balancing:")
    print(df['label'].value_counts())
    print("\nFinal shape:", df.shape)