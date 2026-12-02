
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_sms.csv"
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATASET AND MODEL
# ==================================================

print("\nLoading dataset and trained model...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

# Check required columns
if not {"message", "label"}.issubset(df.columns):
    raise ValueError("Dataset must contain message and label columns.")

df = df.dropna(subset=["message", "label"])

# ==================================================
# 3. PREPARE TEST DATA
# ==================================================

X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset loaded successfully!")
print("Total records:", len(df))
print("Test records:", len(X_test))

# ==================================================
# 4. MAKE PREDICTIONS
# ==================================================

print("\nEvaluating model...")

predictions = model.predict(X_test)

# ==================================================
# 5. CALCULATE PERFORMANCE METRICS
# ==================================================

accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    labels=["ham", "spam"],
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["ham", "spam"]
)

# ==================================================
# 6. DISPLAY RESULTS
# ==================================================

print("\n========== MODEL EVALUATION ==========")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

print("\nMatrix labels: ham, spam")

# ==================================================
# 7. PREPARE EVALUATION EXAMPLES
# ==================================================

results = pd.DataFrame({
    "message": X_test.values,
    "actual_label": y_test.values,
    "predicted_label": predictions
})

results["correct"] = (
    results["actual_label"] == results["predicted_label"]
)

# Add estimated confidence for each prediction
probabilities = model.predict_proba(X_test)

results["confidence"] = (
    probabilities.max(axis=1) * 100
).round(2)

# Save a sample of test predictions
evaluation_examples = results.head(20)

# Save all test predictions
results.to_csv(
    REPORT_DIR / "all_predictions.csv",
    index=False
)

evaluation_examples.to_csv(
    REPORT_DIR / "evaluation_examples.csv",
    index=False
)

# ==================================================
# 8. IDENTIFY FAILURE CASES
# ==================================================

failure_cases = results[
    results["correct"] == False
].copy()

failure_cases.to_csv(
    REPORT_DIR / "failure_cases.csv",
    index=False
)

print("\n========== FAILURE CASE ANALYSIS ==========")

print("Correct predictions:", results["correct"].sum())
print("Incorrect predictions:", len(failure_cases))

if len(failure_cases) > 0:

    print("\nSome incorrect predictions:")

    print(
        failure_cases[
            ["actual_label", "predicted_label", "message"]
        ].head(10).to_string(index=False)
    )

else:

    print("\nNo incorrect predictions found in this test set.")

# ==================================================
# 9. SAVE EVALUATION REPORT
# ==================================================

report_path = REPORT_DIR / "evaluation_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("AI SMS SPAM DETECTOR - MODEL EVALUATION\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Total records: {len(df)}\n")
    file.write(f"Test records: {len(X_test)}\n")

    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(report)

    file.write("\nCONFUSION MATRIX\n")
    file.write("Labels: ham, spam\n")
    file.write(str(matrix))

    file.write("\n\nFAILURE CASE SUMMARY\n")
    file.write(
        f"Correct predictions: {results['correct'].sum()}\n"
    )
    file.write(
        f"Incorrect predictions: {len(failure_cases)}\n"
    )

print("\n========== FILES SAVED ==========")

print("Evaluation report:", report_path)
print("Evaluation examples:", REPORT_DIR / "evaluation_examples.csv")
print("Failure cases:", REPORT_DIR / "failure_cases.csv")

print("\nModel evaluation completed successfully!")
