
import pandas as pd

# Load dataset
file_path = "data/SMSSpamCollection"

data = pd.read_csv(
    file_path,
    sep="\t",
    names=["label", "message"],
    encoding="utf-8"
)

print("Original dataset shape:", data.shape)

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Check duplicate messages
print("\nDuplicate rows:", data.duplicated().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Remove rows with missing values
data = data.dropna()

# Save cleaned dataset
data.to_csv("data/cleaned_sms.csv", index=False)

print("\nCleaned dataset shape:", data.shape)
print("\nClass distribution:")
print(data["label"].value_counts())

print("\nCleaned dataset saved successfully!")
