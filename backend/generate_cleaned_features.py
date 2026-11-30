import pandas as pd
import numpy as np

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


# ==========================================
# STEP 1: LOAD THE CLEANED INTERACTION DATA
# ==========================================

df = pd.read_csv("data/dfi_interactions_cleaned.csv")

print("Cleaned dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: CREATE MORGAN FINGERPRINT GENERATOR
# ==========================================

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)


# ==========================================
# STEP 3: DEFINE FINGERPRINT GENERATION
# ==========================================

def generate_fingerprint(smiles):

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return None

    fingerprint = generator.GetFingerprint(mol)

    # Create a NumPy array to store the fingerprint
    array = np.zeros(2048, dtype=np.int8)

    # Convert the RDKit fingerprint into a NumPy array
    DataStructs.ConvertToNumpyArray(fingerprint, array)

    return array


# ==========================================
# STEP 4: GENERATE FOOD FINGERPRINTS
# ==========================================

food_fingerprints = []

for smiles in df["food_smiles"]:

    fingerprint = generate_fingerprint(smiles)

    food_fingerprints.append(fingerprint)


# ==========================================
# STEP 5: GENERATE DRUG FINGERPRINTS
# ==========================================

drug_fingerprints = []

for smiles in df["drug_smiles"]:

    fingerprint = generate_fingerprint(smiles)

    drug_fingerprints.append(fingerprint)


# ==========================================
# STEP 6: CHECK FOR INVALID SMILES
# ==========================================

invalid_food = sum(fp is None for fp in food_fingerprints)
invalid_drug = sum(fp is None for fp in drug_fingerprints)

print("\nInvalid food SMILES:", invalid_food)
print("Invalid drug SMILES:", invalid_drug)


if invalid_food > 0 or invalid_drug > 0:

    print("\nERROR: Some SMILES could not be converted.")
    print("Please investigate the invalid structures before continuing.")


else:

    # ==========================================
    # STEP 7: COMBINE FOOD AND DRUG FINGERPRINTS
    # ==========================================

    combined_features = []

    for food_fp, drug_fp in zip(
        food_fingerprints,
        drug_fingerprints
    ):

        combined_fp = np.concatenate((food_fp, drug_fp))

        combined_features.append(combined_fp)


    # ==========================================
    # STEP 8: CREATE FEATURE COLUMN NAMES
    # ==========================================

    food_columns = [
        f"food_fp_{i}" for i in range(2048)
    ]

    drug_columns = [
        f"drug_fp_{i}" for i in range(2048)
    ]

    columns = food_columns + drug_columns


    # ==========================================
    # STEP 9: CREATE THE FEATURE DATAFRAME
    # ==========================================

    X = pd.DataFrame(
        combined_features,
        columns=columns
    )


    # ==========================================
    # STEP 10: ADD THE LABEL COLUMN
    # ==========================================

    X["LABEL"] = df["LABEL"].values


    # ==========================================
    # STEP 11: SAVE THE FEATURE DATASET
    # ==========================================

    output_file = "data/dfi_cleaned_fingerprints.csv"

    X.to_csv(output_file, index=False)


    # ==========================================
    # STEP 12: DISPLAY RESULTS
    # ==========================================

    print("\n====================================")
    print("CLEANED FINGERPRINTS GENERATED!")
    print("====================================")

    print("Number of records:", len(X))
    print("Number of food fingerprint features:", 2048)
    print("Number of drug fingerprint features:", 2048)
    print("Total fingerprint features:", 4096)
    print("Label column: LABEL")

    print("\nFeature dataset shape:", X.shape)

    print("\nSaved successfully to:")
    print(output_file)