# restaurant-reviews-sentiment-analysis
An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline that classifies restaurant reviews as positive or negative.

## Tech Stack
- **Language:** Python
- **Data & NLP:** Pandas, NumPy, NLTK (Stopword Removal, Porter Stemming), TF-IDF Vectorizer
- **Machine Learning:** Scikit-learn (Logistic Regression)
- **Visualization:** Matplotlib, Seaborn

## Project Workflow
1. **Text Cleaning:** Removed punctuation and numbers, converted text to lowercase, preserved negation words (`not`), and applied Porter Stemming.
2. **Feature Engineering:** Converted cleaned reviews into numerical feature vectors using TF-IDF (`max_features=1500`).
3. **Model Training & Evaluation:** Trained a Logistic Regression classifier on an 80/20 train-test split and evaluated performance using accuracy, precision, recall, F1-score, and a confusion matrix.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the script: `python sentiment_analysis.py`
