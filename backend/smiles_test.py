#FOOD DATABASE
# import pandas as pd
# from rdkit import Chem

# # Load dataset
# df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

# # Convert food SMILES to RDKit molecules
# df["food_molecule"] = df["food_smiles"].apply(
#     lambda x: Chem.MolFromSmiles(x)
# )

# # Convert drug SMILES to RDKit molecules
# df["drug_molecule"] = df["drug_smiles"].apply(
#     lambda x: Chem.MolFromSmiles(x)
# )

# # Count valid molecules
# food_valid = df["food_molecule"].notna().sum()
# drug_valid = df["drug_molecule"].notna().sum()

# print("Total records:", len(df))
# print("Valid food molecules:", food_valid)
# print("Valid drug molecules:", drug_valid)


#DRUG DATABASE
import pandas as pd
from rdkit import Chem

# Load dataset
df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

# Convert SMILES to RDKit molecules
df["food_molecule"] = df["food_smiles"].apply(
    lambda x: Chem.MolFromSmiles(x)
)

df["drug_molecule"] = df["drug_smiles"].apply(
    lambda x: Chem.MolFromSmiles(x)
)

# Check first food molecule
food_mol = df["food_molecule"].iloc[0]

# Check first drug molecule
drug_mol = df["drug_molecule"].iloc[0]

print("First Food:", df["Food constituents"].iloc[0])
print("Food SMILES:", df["food_smiles"].iloc[0])
print("Food atoms:", food_mol.GetNumAtoms())

print()

print("First Drug:", df["Drug constituents"].iloc[0])
print("Drug SMILES:", df["drug_smiles"].iloc[0])
print("Drug atoms:", drug_mol.GetNumAtoms())