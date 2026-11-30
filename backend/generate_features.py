import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# Load the DFI dataset
df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

# Create Morgan fingerprint generator
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)

# Function to generate fingerprints
def generate_fingerprint(smiles):

    molecule = Chem.MolFromSmiles(smiles)

    fingerprint = generator.GetFingerprint(molecule)

    return np.array(fingerprint)

# Generate food fingerprints
food_features = np.array([
    generate_fingerprint(smiles)
    for smiles in df["food_smiles"]
])

# Generate drug fingerprints
drug_features = np.array([
    generate_fingerprint(smiles)
    for smiles in df["drug_smiles"]
])

# Combine food and drug fingerprints
X = np.concatenate(
    (food_features, drug_features),
    axis=1
)

# Extract labels without changing their meaning
y = df["LABEL"].to_numpy()

# Create feature column names
food_columns = [
    f"food_fp_{i}" for i in range(2048)
]

drug_columns = [
    f"drug_fp_{i}" for i in range(2048)
]

columns = food_columns + drug_columns

# Create final feature dataframe
features_df = pd.DataFrame(X, columns=columns)

# Add the original label
features_df["LABEL"] = y

# Save the generated features
features_df.to_csv(
    "data/dfi_fingerprints.csv",
    index=False
)

print("Fingerprint generation completed!")
print("Number of records:", len(features_df))
print("Number of food fingerprint features:", food_features.shape[1])
print("Number of drug fingerprint features:", drug_features.shape[1])
print("Total molecular features:", X.shape[1])
print("Final dataset shape:", features_df.shape)
print("Saved to data/dfi_fingerprints.csv") 