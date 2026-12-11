# Product Review Sentiment Analysis using NLP

## 1. Project Overview

Product Review Sentiment Analysis is a beginner-level Natural Language Processing (NLP) and Machine Learning project that analyzes customer reviews and classifies them into three sentiment categories:

- **Positive:** The customer is satisfied with the product.
- **Negative:** The customer is dissatisfied with the product.
- **Neutral:** The customer expresses an average or neutral opinion.

The project uses TF-IDF for text feature extraction and Logistic Regression for sentiment classification.

## 2. Project Objectives

- Understand the fundamentals of Natural Language Processing.
- Process and analyze customer product reviews.
- Convert text data into numerical features using TF-IDF.
- Train a machine learning classification model.
- Predict sentiment for new product reviews.
- Evaluate model performance using accuracy and a classification report.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Django | Web framework |
| Pandas | Dataset handling |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |

## 4. Project Structure

```text
Product-Sentiment-Analysis/
│
├── manage.py
├── product_reviews_dataset.csv
├── requirements.txt
├── sentiment_analysis.py
├── sentiment_project/
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
├── analyzer/
│   ├── forms.py
│   ├── ml_model.py
│   ├── tests.py
│   ├── urls.py
│   ├── views.py
│   └── templates/
│       └── analyzer/
│           └── index.html
├── README.md
└── .gitignore
```

## 5. Dataset Information

The project uses a CSV dataset containing 150 product reviews.

| Sentiment | Number of Reviews |
|---|---:|
| Positive | 50 |
| Negative | 50 |
| Neutral | 50 |
| **Total** | **150** |

Each review is labelled with its corresponding sentiment category.

## 6. How the Project Works

1. **Data Collection:** Load product reviews from the CSV dataset.
2. **Data Preparation:** Separate review text and sentiment labels.
3. **Train-Test Split:** Divide the dataset into training and testing sets.
4. **Text Vectorization:** Apply TF-IDF to convert text into numerical features.
5. **Model Training:** Train a Logistic Regression classifier.
6. **Model Evaluation:** Evaluate predictions using accuracy, precision, recall, F1-score and a confusion matrix.
7. **Sentiment Prediction:** Accept new product reviews and predict their sentiment.

## 7. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Product-Sentiment-Analysis.git
```

### Step 2: Open the project folder

```bash
cd Product-Sentiment-Analysis
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Apply migrations and start the Django server

```bash
python manage.py migrate
python manage.py runserver
```

### Step 5: Analyze a product review

Open `http://127.0.0.1:8000/` in your browser, enter a product review, and click **Analyze Sentiment** to view the predicted sentiment (`POSITIVE`, `NEGATIVE`, or `NEUTRAL`) along with the model evaluation summary.

You can also send a `POST` request to `/api/predict/` with JSON (`{"review": "The product is excellent and I love it."}`).

To run tests:

```bash
python manage.py test
```

## 8. Example

**Input:**
```text
The product is excellent and I love it.
```

**Expected Output:**
```text
Predicted Sentiment: POSITIVE
```

## 9. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The actual evaluation results are generated when the program runs.

## 10. Limitations

- The dataset is relatively small.
- Predictions may not always be accurate for unfamiliar reviews.
- Sarcasm and complex sentence meanings can be difficult to classify.
- The model's performance depends on the quality and diversity of the training data.

## 11. Future Improvements

- Increase the size and diversity of the dataset.
- Improve text preprocessing.
- Experiment with other machine learning algorithms.
- Develop a simple web interface.
- Explore deep learning models for sentiment analysis.

## 12. Author

**Shivam Patidar**

B.Tech Artificial Intelligence and Machine Learning Student

---

*This project was developed as an academic assignment to understand Natural Language Processing and Machine Learning concepts.*
