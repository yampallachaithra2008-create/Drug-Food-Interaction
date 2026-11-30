import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("data/dfi_interactions_cleaned.csv")

print("Cleaned dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check for conflicting labels
pair_labels = df.groupby(
    ["Food constituents", "Drug constituents"]
)["LABEL"].nunique()

remaining_conflicts = pair_labels[pair_labels > 1]

print("\nRemaining conflicting pairs:", len(remaining_conflicts))

# Check label distribution
print("\nLabel distribution:")
print(df["LABEL"].value_counts())

# Check duplicate rows
print("\nDuplicate rows:", df.duplicated().sum())

print("\nVerification completed.")