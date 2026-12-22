import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


def build_vectorizer():
    """Creates a balanced n-gram TF-IDF vectorizer tuned for short headlines."""
    return TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )


def build_model():
    """Creates a balanced Logistic Regression classifier resilient to class skew."""
    return LogisticRegression(
        C=10.0,
        max_iter=1000,
        class_weight='balanced',
    )


def train_model(
    dataset_path='dataset.csv',
    model_path='model.pkl',
    vectorizer_path='vectorizer.pkl',
    return_metrics=False,
):
    """Loads dataset.csv, evaluates via CV, trains TF-IDF + LR, saves pickles."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found.")

    df = pd.read_csv(dataset_path).dropna(subset=['text', 'label'])
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].astype(int)
    df = df[df['text'] != '']
    df = df.drop_duplicates(subset=['text'], keep='last').reset_index(drop=True)

    vectorizer = build_vectorizer()
    X_tfidf = vectorizer.fit_transform(df['text'])
    y = df['label']

    model = build_model()
    model.fit(X_tfidf, y)

    y_pred = model.predict(X_tfidf)
    accuracy = float(accuracy_score(y, y_pred))

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)

    if not return_metrics:
        return model, vectorizer, accuracy, len(df)

    class_counts = y.value_counts().to_dict()
    real_count = int(class_counts.get(1, 0))
    fake_count = int(class_counts.get(0, 0))
    min_class = min(real_count, fake_count)

    cv_acc = None
    cv_f1 = None
    if min_class >= 5:
        splits = min(5, min_class)
        cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
        cv_pipe_scores = []
        cv_f1_scores = []
        for train_idx, val_idx in cv.split(df['text'], y):
            vec_cv = build_vectorizer()
            X_tr = vec_cv.fit_transform(df['text'].iloc[train_idx])
            X_va = vec_cv.transform(df['text'].iloc[val_idx])
            clf_cv = build_model()
            clf_cv.fit(X_tr, y.iloc[train_idx])
            preds = clf_cv.predict(X_va)
            cv_pipe_scores.append(accuracy_score(y.iloc[val_idx], preds))
            cv_f1_scores.append(f1_score(y.iloc[val_idx], preds, zero_division=0))
        cv_acc = round(float(sum(cv_pipe_scores) / len(cv_pipe_scores)) * 100, 2)
        cv_f1 = round(float(sum(cv_f1_scores) / len(cv_f1_scores)) * 100, 2)

    metrics = {
        'total_rows': len(df),
        'real_count': real_count,
        'fake_count': fake_count,
        'train_accuracy': round(accuracy * 100, 2),
        'cv_accuracy': cv_acc,
        'cv_f1': cv_f1,
    }
    return model, vectorizer, metrics


if __name__ == '__main__':
    print("Loading dataset and training model...")
    _, _, m = train_model(return_metrics=True)
    print(
        f"Model Training Complete on {m['total_rows']} articles "
        f"(REAL: {m['real_count']}, FAKE: {m['fake_count']})"
    )
    print(f"Train Accuracy: {m['train_accuracy']:.2f}% | CV Accuracy: {m['cv_accuracy']}% | CV F1: {m['cv_f1']}%")
    print("Saved model.pkl and vectorizer.pkl")
