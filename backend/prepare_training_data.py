import pandas as pd

# Load the original interaction dataset
df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

print("Original dataset shape:", df.shape)

# Find food-drug pairs that have conflicting labels
pair_labels = df.groupby(
    ["Food constituents", "Drug constituents"]
)["LABEL"].nunique()

conflicting_pairs = pair_labels[pair_labels > 1].index

print("Number of conflicting pairs:", len(conflicting_pairs))

# Separate conflicting records from the remaining records
conflict_mask = df.set_index(
    ["Food constituents", "Drug constituents"]
).index.isin(conflicting_pairs)

conflicts = df[conflict_mask].copy()
cleaned = df[~conflict_mask].copy()

# Save conflicting records for later investigation
conflicts.to_csv(
    "data/conflicting_interactions.csv",
    index=False
)

# Keep only records with valid labels
cleaned = cleaned.dropna(subset=["LABEL"])

# Save the dataset with conflicting pairs excluded
cleaned.to_csv(
    "data/dfi_interactions_cleaned.csv",
    index=False
)

print("\n========== DATA PREPARATION ==========")
print("Original records:", len(df))
print("Records excluded due to conflicting pairs:", len(conflicts))
print("Remaining records:", len(cleaned))

print("\nLabel distribution in remaining records:")
print(cleaned["LABEL"].value_counts())

print("\nCleaned dataset saved to:")
print("data/dfi_interactions_cleaned.csv")

print("\nConflicting records saved to:")
print("data/conflicting_interactions.csv")