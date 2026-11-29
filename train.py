import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_model(
    dataset_path='dataset.csv',
    model_path='model.pkl',
    vectorizer_path='vectorizer.pkl',
):
    """Loads dataset.csv, trains TF-IDF + Logistic Regression, saves pickles, and returns artifacts."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found.")

    df = pd.read_csv(dataset_path).dropna(subset=['text', 'label'])
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].astype(int)
    df = df[df['text'] != '']

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_tfidf = vectorizer.fit_transform(df['text'])

    # Higher C keeps predictions decisive for short headline inputs
    model = LogisticRegression(C=100.0, max_iter=500)
    model.fit(X_tfidf, df['label'])

    y_pred = model.predict(X_tfidf)
    accuracy = accuracy_score(df['label'], y_pred)

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)

    return model, vectorizer, accuracy, len(df)


if __name__ == '__main__':
    print("Loading dataset and training model...")
    _, _, accuracy, total_rows = train_model()
    print(f"Model Training Complete on {total_rows} articles! Accuracy: {accuracy * 100:.2f}%")
    print("Saved model.pkl and vectorizer.pkl")
