import pandas as pd

# Load the generated fingerprint dataset
df = pd.read_csv("data/dfi_fingerprints.csv")

print("========== DATASET VERIFICATION ==========")

print("Dataset shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Check missing values
print("\nMissing values:", df.isnull().sum().sum())

# Check label distribution
print("\nLabel distribution:")
print(df["LABEL"].value_counts())

# Separate features and target
X = df.drop(columns=["LABEL"])
y = df["LABEL"]

print("\nNumber of molecular features:", X.shape[1])
print("Number of target labels:", len(y))

# Check fingerprint values
unique_values = set(X.stack().unique())

print("\nUnique fingerprint values:", unique_values)

if unique_values.issubset({0, 1}):
    print("Fingerprint values are binary: YES")
else:
    print("Fingerprint values are binary: NO")

print("\n========== VERIFICATION COMPLETED ==========")