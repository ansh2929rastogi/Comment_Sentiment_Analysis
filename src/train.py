#NOW WE 
# Split data
# Convert text → numerical vectors (TF-IDF)
# Train baseline model
# Evaluate properly (Macro F1)

import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preprocess import preprocess , balance_dataset
from sklearn.svm import LinearSVC
from ingest import load_data
from sklearn.linear_model import SGDClassifier # kept as final model because it is fast and almost
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def train():
    # LOAD AND PRE-PROCESS
    df = load_data("Data/Reviews.csv")
    df = preprocess(df)
    df = balance_dataset(df)

    # TRAIN-TEST SPLIT
    x_train, x_test, y_train, y_test = train_test_split(
        df['clean_text'],
        df['label'], 
        test_size=0.2,
        random_state=42,
        stratify=df['label']
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1,2),
        min_df=5,
        max_df=0.9,
        stop_words='english'
    )

    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    # # LOGISTIC REGRESSION
    # model = LogisticRegression(
    #     class_weight='balanced',
    #     max_iter=300
    # )
    # model.fit(x_train_vec, y_train)
    # preds = model.predict(x_test_vec)
    # print("\nClassification Report:\n")
    # print(classification_report(y_test, preds))

    # # LINEAR SVM
    # model = LinearSVC(
    #     #class_weight='balanced' instead of this we will
    #     class_weight={
    #     "negative": 2.0, #negative= double penalty
    #     "neutral": 1.5, #neutral=slight boost
    #     "positive": 1.0} #positive=baseline
    # )
    # model.fit(x_train_vec, y_train)
    # preds = model.predict(x_test_vec)
    # print("\nClassification Report:\n")
    # print(classification_report(y_test, preds))

    # SGDClassifier
    model = SGDClassifier(
        loss='log_loss',
        class_weight='balanced',
        n_jobs=-1,
        max_iter=1000,
        random_state=42
    )

    model.fit(x_train_vec, y_train)

    preds = model.predict(x_test_vec)

    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    # Confusion Matrix (Restored and Corrected Indentation)
    cm = confusion_matrix(y_test, preds, labels=["negative", "neutral", "positive"])

    plt.figure()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["negative", "neutral", "positive"],
        yticklabels=["negative", "neutral", "positive"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

    # SAVE MODEL AND VECTORIZER
    # Using absolute paths to ensure the model is saved in the 'models' folder at the project root.
    # This prevents issues where the model is saved in the wrong location if the script is run from the 'src' directory.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump(model, os.path.join(models_dir, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(models_dir, "vectorizer.pkl"))

    print(f"\nModel and vectorizer saved in: {models_dir}")

if __name__ == "__main__":
    train()