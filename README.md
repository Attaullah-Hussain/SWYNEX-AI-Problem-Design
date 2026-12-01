# AI-Based SMS Spam Detection System

An intelligent SMS classification application that uses Machine Learning and Natural Language Processing (NLP) to identify whether an SMS message is Spam or Ham (Normal).

## Project Overview

SMS spam messages can contain unwanted promotions, fraudulent offers, and suspicious links. This project develops a machine-learning-based solution that analyzes SMS text and classifies messages into two categories:

- **Spam:** Unwanted or suspicious messages.
- **Ham:** Normal messages.

The system uses TF-IDF for text feature extraction and Multinomial Naive Bayes for classification.

## Features

- SMS spam and normal message classification.
- Automatic text feature extraction using TF-IDF.
- Machine learning model trained on the SMS Spam Collection dataset.
- Interactive Streamlit web application.
- Prediction confidence display.
- Example SMS messages for testing.
- Prediction history during the current application session.
- Clear history functionality.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset handling |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Multinomial Naive Bayes | Classification algorithm |
| Streamlit | Web application |
| Joblib | Saving and loading the trained model |

## Dataset

**SMS Spam Collection Dataset**

Source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Original dataset: 5,572 SMS messages.

After removing duplicate rows and checking missing values, 5,169 messages remained.

## Machine Learning Workflow

1. Load the SMS dataset.
2. Inspect missing values and duplicate records.
3. Remove duplicate and missing rows.
4. Separate SMS messages and their labels.
5. Split the dataset into 80% training and 20% testing data.
6. Convert text into numerical features using TF-IDF.
7. Train the Multinomial Naive Bayes classifier.
8. Evaluate the model using classification metrics.
9. Save the trained model.
10. Use the model through the Streamlit application.

## Model Evaluation

The model was evaluated on a held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 96.71% |
| Spam Precision | 1.00 |
| Spam Recall | 0.74 |
| Spam F1-score | 0.85 |
| Test Samples | 1,034 |

**Confusion Matrix**

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 903 | 0 |
| Spam | 34 | 97 |

The model correctly classified 1,000 out of 1,034 test messages. It missed 34 actual spam messages, so further improvement is possible.

## Project Structure

```text
SWYNEX-AI-Problem-Design/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── SMSSpamCollection
│   ├── cleaned_sms.csv
│   └── readme
│
├── models/
│   └── spam_classifier.joblib
│
├── src/
│   ├── prepare_data.py
│   └── train_model.py
│
├── docs/
├── images/
└── notebooks/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Attaullah-Hussain/SWYNEX-AI-Problem-Design.git
```

### 2. Open the project folder

```bash
cd SWYNEX-AI-Problem-Design
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

### Train the model again

If you want to retrain the model:

```bash
python src/prepare_data.py
python src/train_model.py
```

## How to Use

1. Open the web application.
2. Enter an SMS message or select an example.
3. Click **Analyze Message**.
4. View the predicted category: Spam or Ham.
5. Review the model's estimated confidence.
6. View previous predictions in the session history.

## Limitations

- The model may incorrectly classify some messages.
- The dataset may not represent every modern spam pattern.
- The displayed confidence is an estimated model probability, not a guarantee of correctness.
- The application is an academic prototype, not a production-grade security filter.

## Author and Project Information

**Project:** AI-Based SMS Spam Detection System  
**Organization:** SWYNEX  
**Repository:** https://github.com/Attaullah-Hussain/SWYNEX-AI-Problem-Design

Developed as part of an AI/ML project focused on practical machine learning implementation.