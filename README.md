
## Task 3: Intelligent Feature and Model Evaluation

### Intelligent Features
- SMS spam and ham classification.
- Confidence-based prediction assessment.
- Input validation and error handling.
- Prediction history.
- Interactive Streamlit interface.

### Model Evaluation

The model was evaluated using a held-out test dataset.

| Metric | Result |
|---|---:|
| Total cleaned messages | 5,169 |
| Test messages | 1,034 |
| Test accuracy | 96.71% |
| Correct predictions | 1,000 |
| Incorrect predictions | 34 |

### Classification Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| HAM | 0.96 | 1.00 | 0.98 |
| SPAM | 1.00 | 0.74 | 0.85 |

### Confusion Matrix

| Actual / Predicted | HAM | SPAM |
|---|---:|---:|
| HAM | 903 | 0 |
| SPAM | 34 | 97 |

### Failure Case Analysis

The evaluation identified 34 incorrect predictions.

All 34 errors were spam messages incorrectly classified as ham.

This shows that the model can miss some spam messages, even when its confidence score is high.

### Evaluation Files

- `reports/evaluation_report.txt`
- `reports/evaluation_examples.csv`
- `reports/failure_cases.csv`
- `reports/all_predictions.csv`

### Limitations

- The model may incorrectly classify some spam messages as normal.
- High confidence does not guarantee a correct prediction.
- Performance on new, unseen messages may differ from the test results.
