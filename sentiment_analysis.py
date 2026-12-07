
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
# 1. Load dataset
data = pd.read_csv("product_reviews_dataset.csv")
print("Total Reviews:", len(data))

print("\nSentiment Distribution:")
print(data["sentiment"].value_counts())
# 2. Separate reviews and labels
X = data["review"]
y = data["sentiment"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 4. Convert text into numerical values
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=1000
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# 5. Train machine learning model
model = LogisticRegression(
    max_iter=1000,
    C=1.0
)
model.fit(X_train, y_train)

# 6. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Generate Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["negative", "neutral", "positive"]
)

print("\nConfusion Matrix:")
print(cm)

# 7. Test your own product reviews
print("\nPRODUCT SENTIMENT ANALYZER")
print("Type 'exit' to stop")

while True:
    review = input("\nEnter product review: ")

    if review.lower() == "exit":
        break

    if not review.strip():
        print("Please enter a review.")
        continue

    review_vector = vectorizer.transform([review])

    result = model.predict(review_vector)

    print("Predicted Sentiment:", result[0].upper())
