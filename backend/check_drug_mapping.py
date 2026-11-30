import pandas as pd

# Load the drug mapping and interaction datasets
drug_df = pd.read_csv("data/drug_mapping.csv")
interaction_df = pd.read_csv("data/dfi_interactions_cleaned.csv")

# Get unique drug names from both datasets
mapped_drugs = set(
    drug_df["Name"].dropna().astype(str).str.strip().str.lower()
)

interaction_drugs = set(
    interaction_df["Drug constituents"]
    .dropna()
    .astype(str)
    .str.strip()
    .str.lower()
)

# Compare the names
matched_drugs = mapped_drugs.intersection(interaction_drugs)
unmatched_drugs = interaction_drugs - mapped_drugs

print("\n========== DRUG MAPPING CHECK ==========")
print("Unique drugs in mapping dataset:", len(mapped_drugs))
print("Unique drugs in interaction dataset:", len(interaction_drugs))
print("Matching drug names:", len(matched_drugs))
print("Interaction drugs without a mapping:", len(unmatched_drugs))

print("\nFirst 20 unmatched drug names:")
for drug in sorted(unmatched_drugs)[:20]:
    print(drug)