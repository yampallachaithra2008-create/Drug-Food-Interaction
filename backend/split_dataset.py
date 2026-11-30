import pandas as pd
from sklearn.model_selection import train_test_split

# Load the cleaned fingerprint dataset
df = pd.read_csv("data/dfi_cleaned_fingerprints.csv")

print("Fingerprint dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Separate input features and target labels
X = df.drop("LABEL", axis=1)
y = df["LABEL"]

# Split the dataset: 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display the sizes of the datasets
print("\n====================================")
print("TRAIN-TEST SPLIT COMPLETED!")
print("====================================")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# Save the training and testing datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)

y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\nAll four files saved successfully inside the data folder!")