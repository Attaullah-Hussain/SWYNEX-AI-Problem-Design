# AI Problem Design
## AI-Based SMS Spam Detection System

**Organization:** SWYNEX Technologies  
**Internship Task:** Task 1 – AI Problem Design  
**Project Category:** Artificial Intelligence / Machine Learning  
**AI Use Case:** Text Classification  
**Domain:** Natural Language Processing (NLP)

---

## 1. Problem Overview

Mobile phone users frequently receive unwanted SMS messages containing misleading promotions, suspicious links, fraudulent offers, and advertisements.

Identifying these messages manually can be difficult and time-consuming.

This project proposes an AI-Based SMS Spam Detection System that analyzes the content of SMS messages and classifies them into two categories:

- **Spam:** Unwanted or potentially suspicious messages.
- **Ham:** Normal messages that are not labeled as spam.

The main objective is to explore how Artificial Intelligence and Machine Learning can help automatically identify unwanted SMS messages.

## 2. Problem Statement

The increasing number of unwanted SMS messages creates difficulties for mobile phone users.

Traditional manual identification requires users to read and evaluate messages themselves.

The proposed system will use Natural Language Processing and machine learning classification techniques to analyze message text and predict whether a message belongs to the Spam or Ham category.

The system will provide a classification result to help users recognize potentially unwanted messages.

## 3. Target Users

The intended users include:

1. Mobile phone users who frequently receive SMS messages.
2. Individuals who want to identify unwanted messages.
3. Users who want assistance recognizing suspicious SMS content.

## 4. Proposed AI Solution

The proposed solution is a text classification system using Natural Language Processing (NLP) and supervised Machine Learning.

### Proposed Workflow

1. **Message Input:** The user provides an SMS message.
2. **Text Preprocessing:** The message is cleaned and prepared for analysis.
3. **Feature Extraction:** Text is converted into numerical features that a machine learning model can understand.
4. **Classification:** A trained machine learning model analyzes the message.
5. **Prediction:** The system classifies the message as Spam or Ham.
6. **Output:** The predicted category is displayed to the user.

### Proposed Machine Learning Techniques

The following techniques may be explored:

- Multinomial Naive Bayes
- Logistic Regression
- TF-IDF (Term Frequency–Inverse Document Frequency)

These are proposed techniques; the final model will be selected after experimentation.

## 5. Data Source

The project will use the SMS Spam Collection dataset from the UCI Machine Learning Repository.

**Dataset Details:**

- Dataset Name: SMS Spam Collection
- Total Messages: 5,574
- Data Type: Text Messages
- Classification Labels: Spam and Ham
- Source: UCI Machine Learning Repository

**Dataset Link:**

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The dataset provides labeled SMS messages that can be used to train and evaluate a supervised classification model.

## 6. Constraints and Limitations

The proposed system has several limitations:

1. **Language Limitation:** The selected dataset primarily contains English SMS messages.
2. **Dataset Limitation:** The dataset may not represent every type of modern spam message.
3. **Misclassification:** Legitimate messages may sometimes be classified as spam, and spam messages may be classified as legitimate.
4. **New Spam Techniques:** New message patterns may not be recognized by a model trained on older data.
5. **Context Limitation:** The system analyzes message text and may not understand the complete context or verify whether a sender is trustworthy.

## 7. Evaluation Approach

The model will be evaluated using standard classification metrics.

### Evaluation Metrics

**1. Accuracy**

Measures the percentage of total predictions that are correct.

**2. Precision**

Measures how many messages predicted as Spam are actually Spam.

**3. Recall**

Measures how many actual Spam messages are successfully detected.

**4. F1-Score**

Provides a balance between Precision and Recall.

**5. Confusion Matrix**

Shows correct and incorrect predictions for both Spam and Ham categories.

### Proposed Evaluation Strategy

- Divide the dataset into 80% training data and 20% testing data.
- Use stratified sampling to preserve the class distribution.
- Train the selected classification model using the training dataset.
- Evaluate its predictions using the testing dataset.
- Compare the performance of candidate classification algorithms.

No model performance results are claimed at this design stage.

## 8. Expected Outcome

The expected outcome is a machine learning-based SMS classification system that can:

- Analyze SMS message content.
- Identify patterns associated with unwanted messages.
- Classify messages into Spam and Ham categories.
- Provide predictions to help users recognize potentially unwanted messages.

The system will support users but will not guarantee that every spam or fraudulent message is detected.

## 9. Future Improvements

Possible future improvements include:

- Support for additional languages.
- Detection of suspicious URLs.
- Integration with a mobile application.
- Regular model updates using new labeled messages.
- Improved detection of emerging spam techniques.

## 10. Conclusion

The AI-Based SMS Spam Detection System addresses a practical problem using Artificial Intelligence, Natural Language Processing, and supervised Machine Learning.

The proposed design defines the problem, identifies target users, selects a public dataset, describes system limitations, and establishes an evaluation methodology.

This project provides a foundation for developing and evaluating an AI-based text classification solution.

---

**Project Status:** Problem Design Completed – Model Development Not Yet Started.

**Organization:** SWYNEX Technologies