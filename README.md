
# Restaurant Reviews Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline that classifies restaurant reviews as **Positive (`1`)** or **Negative (`0`)** with **85% accuracy**.

## Tech Stack
- **Language:** Python
- **Data & NLP:** Pandas, NumPy, NLTK (Stopword Removal, Porter Stemming), TF-IDF Vectorizer
- **Machine Learning:** Scikit-learn (Logistic Regression)
- **Visualization:** Matplotlib, Seaborn

## Project Architecture & Workflow
1. **Text Preprocessing:** Stripped punctuation and numbers, standardized text to lowercase, preserved critical negation words (`not`), and reduced words to their root forms using Porter Stemming.
2. **Feature Engineering:** Transformed cleaned text into numerical feature vectors using TF-IDF (`max_features=1500`).
3. **Model Training & Evaluation:** Split the dataset (80% train / 20% test), trained a Logistic Regression classifier, and evaluated performance across accuracy, precision, recall, F1-score, and a confusion matrix.

## Sample Terminal Output
```text
Model Accuracy: 85.00%

Classification Report:
              precision    recall  f1-score   support

           0       0.84      0.86      0.85       100
           1       0.86      0.84      0.85       100

    accuracy                           0.85       200
```

## Key Takeaways
- Preserving negation words like `not` during stopword removal prevents false positives on negative reviews (e.g., *"not tasty"*).
- TF-IDF outperformed raw bag-of-words counts by down-weighting common filler words across reviews.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd restaurant-reviews-sentiment-analysis
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline:
   ```bash
   python sentiment_analysis.py
   ```
## Confusion Matrix
![Confusion Matrix](confusion_matrix.png)
