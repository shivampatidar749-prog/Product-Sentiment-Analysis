from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from django.conf import settings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

SENTIMENT_LABELS = ["negative", "neutral", "positive"]


@dataclass(frozen=True)
class SentimentModelBundle:
    """Trained TF-IDF + LogisticRegression model and evaluation metrics."""

    vectorizer: TfidfVectorizer
    model: LogisticRegression
    total_reviews: int
    sentiment_distribution: dict[str, int]
    accuracy: float
    classification_report_text: str
    confusion_matrix_rows: list[list[int]]


def _dataset_path() -> Path:
    return Path(settings.BASE_DIR) / "product_reviews_dataset.csv"


@lru_cache(maxsize=1)
def get_model_bundle() -> SentimentModelBundle:
    """Load the review dataset, train the sentiment classifier, and cache metrics."""
    data = pd.read_csv(_dataset_path())

    X = data["review"]
    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=1000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = round(accuracy_score(y_test, predictions) * 100, 2)
    report = classification_report(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=SENTIMENT_LABELS).tolist()

    distribution = {
        str(label): int(count)
        for label, count in data["sentiment"].value_counts().items()
    }

    return SentimentModelBundle(
        vectorizer=vectorizer,
        model=model,
        total_reviews=len(data),
        sentiment_distribution=distribution,
        accuracy=accuracy,
        classification_report_text=report,
        confusion_matrix_rows=cm,
    )


def predict_sentiment(review: str) -> dict[str, object]:
    """Predict sentiment label and class probabilities for a product review."""
    cleaned_review = review.strip() if review else ""
    if not cleaned_review:
        raise ValueError("Please enter a review.")

    bundle = get_model_bundle()
    review_vector = bundle.vectorizer.transform([cleaned_review])
    predicted_label = str(bundle.model.predict(review_vector)[0])

    probabilities = {
        str(label): round(float(prob) * 100, 2)
        for label, prob in zip(
            bundle.model.classes_, bundle.model.predict_proba(review_vector)[0]
        )
    }

    return {
        "review": cleaned_review,
        "sentiment": predicted_label,
        "sentiment_upper": predicted_label.upper(),
        "probabilities": probabilities,
    }


def get_evaluation_summary() -> dict[str, object]:
    """Return dataset counts and test-set evaluation metrics for display."""
    bundle = get_model_bundle()
    confusion_matrix_table = [
        {"label": label, "counts": row}
        for label, row in zip(SENTIMENT_LABELS, bundle.confusion_matrix_rows)
    ]
    return {
        "total_reviews": bundle.total_reviews,
        "sentiment_distribution": bundle.sentiment_distribution,
        "accuracy": bundle.accuracy,
        "classification_report": bundle.classification_report_text,
        "confusion_matrix_labels": SENTIMENT_LABELS,
        "confusion_matrix_rows": bundle.confusion_matrix_rows,
        "confusion_matrix_table": confusion_matrix_table,
    }
