import pandas as pd
import numpy as np
import joblib

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


# ============================================================
# 1. LOAD MAPPING FILES
# ============================================================

food_mapping = pd.read_csv(
    "data/food_name_compound_smiles_cleaned.csv"
)

drug_mapping = pd.read_csv(
    "data/drug_mapping.csv"
)

print("Food mapping loaded:", food_mapping.shape)
print("Drug mapping loaded:", drug_mapping.shape)


# ============================================================
# 2. CREATE THE SAME MORGAN FINGERPRINT GENERATOR
#    USED DURING MODEL TRAINING
# ============================================================

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)


# ============================================================
# 3. FUNCTION TO GENERATE FINGERPRINT
# ============================================================

def generate_fingerprint(smiles):

    molecule = Chem.MolFromSmiles(str(smiles))

    if molecule is None:
        return None

    fingerprint = generator.GetFingerprint(molecule)

    array = np.zeros(
        2048,
        dtype=np.int8
    )

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        array
    )

    return array


# ============================================================
# 4. GET FOOD
# ============================================================

food_name = "spinach"

food_rows = food_mapping[
    food_mapping["food_name"].str.lower() == food_name.lower()
]

if food_rows.empty:

    print("\nFood not found!")
    exit()


# ------------------------------------------------------------
# For this test, use the first mapped constituent.
#
# NOTE:
# This is only a controlled test.
# A final application can handle multiple constituents
# separately.
# ------------------------------------------------------------

food_row = food_rows.iloc[0]

food_compound = food_row["compound_name"]
food_smiles = food_row["smiles"]


print("\n========== FOOD ==========")

print("Food:", food_name)

print(
    "Selected constituent:",
    food_compound
)

print(
    "SMILES:",
    food_smiles
)


# ============================================================
# 5. GET DRUG
# ============================================================

drug_name = "fenofibrate"

drug_rows = drug_mapping[
    drug_mapping["Name"].str.lower() == drug_name.lower()
]

if drug_rows.empty:

    print("\nDrug not found!")
    exit()


drug_row = drug_rows.iloc[0]

drug_smiles = drug_row["SMILES"]


print("\n========== DRUG ==========")

print("Drug:", drug_name)

print(
    "SMILES:",
    drug_smiles
)


# ============================================================
# 6. GENERATE FOOD FINGERPRINT
# ============================================================

food_features = generate_fingerprint(
    food_smiles
)

if food_features is None:

    print("\nERROR: Invalid food SMILES!")
    exit()


# ============================================================
# 7. GENERATE DRUG FINGERPRINT
# ============================================================

drug_features = generate_fingerprint(
    drug_smiles
)

if drug_features is None:

    print("\nERROR: Invalid drug SMILES!")
    exit()


# ============================================================
# 8. COMBINE FOOD + DRUG FEATURES
# ============================================================

combined_features = np.concatenate(
    [
        food_features,
        drug_features
    ]
)


# ============================================================
# 9. DISPLAY FEATURE INFORMATION
# ============================================================

print("\n========== FEATURES ==========")

print(
    "Food fingerprint size:",
    len(food_features)
)

print(
    "Drug fingerprint size:",
    len(drug_features)
)

print(
    "Combined feature size:",
    len(combined_features)
)

print(
    "Food active bits:",
    np.sum(food_features)
)

print(
    "Drug active bits:",
    np.sum(drug_features)
)


# ============================================================
# 10. VERIFY THAT WE HAVE 4096 FEATURES
# ============================================================

if len(combined_features) != 4096:

    print("\nERROR: Feature size is not 4096!")

    exit()

else:

    print(
        "\n4096-feature format verified!"
    )


# ============================================================
# 11. LOAD THE TRAINED XGBOOST MODEL
# ============================================================

model_file = "data/xgboost_model.pkl"

model = joblib.load(
    model_file
)

print("\n========== MODEL ==========")

print(
    "XGBoost model loaded successfully!"
)

print(
    "Model file:",
    model_file
)


# ============================================================
# 12. PREPARE INPUT FOR XGBOOST
# ============================================================

# Convert the single feature vector into
# a 2-dimensional array because XGBoost
# expects rows × features.

input_features = combined_features.reshape(
    1,
    -1
)


# ============================================================
# 13. PREDICT INTERACTION
# ============================================================

prediction = model.predict(
    input_features
)


# ============================================================
# 14. GET PREDICTION PROBABILITY
# ============================================================

probability = model.predict_proba(
    input_features
)


# ============================================================
# 15. DISPLAY FINAL RESULT
# ============================================================

predicted_label = int(
    prediction[0]
)

print("\n========================================")
print("       DRUG–FOOD INTERACTION TEST")
print("========================================")

print(
    "Food:",
    food_name
)

print(
    "Food constituent:",
    food_compound
)

print(
    "Drug:",
    drug_name
)

print(
    "Predicted label:",
    predicted_label
)


# ------------------------------------------------------------
# Display probability if available
# ------------------------------------------------------------

if probability.shape[1] == 2:

    non_interaction_probability = probability[0][0]

    interaction_probability = probability[0][1]

    print(
        "Non-interaction probability:",
        round(
            non_interaction_probability * 100,
            2
        ),
        "%"
    )

    print(
        "Interaction probability:",
        round(
            interaction_probability * 100,
            2
        ),
        "%"
    )


# ============================================================
# 16. CONVERT LABEL INTO HUMAN-READABLE RESULT
# ============================================================

print("\n========== RESULT ==========")

if predicted_label == 1:

    print(
        "Prediction: INTERACTION DETECTED"
    )

else:

    print(
        "Prediction: NO INTERACTION DETECTED"
    )


print("\n========================================")
print("FOOD + DRUG → RDKit → 4096 FEATURES")
print("→ XGBOOST → PREDICTION")
print("========================================")