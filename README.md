# SWYNEX SMS Spam Detector

A beginner-friendly AI application that classifies SMS messages as **spam** or **ham** (normal) and shows how confident the model is.

## 1. Problem
Spam SMS messages waste time and can be used for scams and phishing. This project helps users check whether a text message is spam or ham, using a simple machine learning model and an easy web interface.

## 2. Method
- **Dataset:** [dataset name, e.g. SMS Spam Collection], 5,169 cleaned messages
- **Preprocessing:** [e.g. lowercasing, removing duplicates, TF-IDF text vectorization]
- **Model:** [e.g. Multinomial Naive Bayes / Logistic Regression]
- **Evaluation:** held-out test set of 1,034 messages
- **Interface:** Streamlit web app
- **Libraries:** [Python, scikit-learn, pandas, Streamlit]

### Intelligent Features
- SMS spam and ham classification
- Confidence-based prediction assessment
- Input validation and error handling
- Prediction history
- Interactive Streamlit interface

## 3. Demo
### How to run
```bash
git clone https://github.com/[your-username]/[your-repo].git
cd [your-repo]
pip install -r requirements.txt
streamlit run app.py
```

**How to use:** type or paste an SMS message, click **Predict**, and see the label (SPAM or HAM), the confidence score, and your prediction history.

## 4. Model Evaluation
| Metric | Result |
|---|---|
| Total cleaned messages | 5,169 |
| Test messages | 1,034 |
| Test accuracy | 96.71% |
| Correct predictions | 1,000 |
| Incorrect predictions | 34 |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| HAM | 0.96 | 1.00 | 0.98 |
| SPAM | 1.00 | 0.74 | 0.85 |

**Confusion matrix**

| Actual / Predicted | HAM | SPAM |
|---|---|---|
| HAM | 903 | 0 |
| SPAM | 34 | 97 |

### Failure case analysis
All 34 errors were spam messages classified as ham. The model never marked a normal message as spam, but it misses about 26% of spam, sometimes with high confidence.

### Evaluation files
- `reports/evaluation_report.txt`
- `reports/evaluation_examples.csv`
- `reports/failure_cases.csv`
- `reports/all_predictions.csv`

## 5. Limitations
- Some spam messages are wrongly classified as normal (spam recall is 74%).
- High confidence does not guarantee a correct prediction.
- Performance on new, unseen messages may differ from the test results.
- The model is trained on [dataset name] and may not handle new spam styles, other languages, or slang well.

## 6. Ethics Notes
- **Privacy:** Messages may contain personal information. This app [does not store messages permanently / only keeps history during the session]. Do not enter sensitive data.
- **Bias:** The model learns from its training data, so it may be less accurate on language styles or topics that are rare in that data.
- **Responsible use:** This tool is a learning project and should not be the only filter for important messages. Missed spam and human review matter.
- **Transparency:** Confidence scores are shown to users, but they are estimates, not guarantees.

## Author
[Attaullah Hussain] – SWYNEX Project
