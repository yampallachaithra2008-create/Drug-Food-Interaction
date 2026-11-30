import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

# Load dataset
df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

# Get first food molecule
food_smiles = df["food_smiles"].iloc[0]
food_name = df["Food constituents"].iloc[0]

# Convert SMILES to molecule
mol = Chem.MolFromSmiles(food_smiles)

# Draw molecule
image = Draw.MolToImage(mol, size=(500, 500))

# Save image
image.save("food_molecule.png")

print("Food:", food_name)
print("Molecular structure saved as food_molecule.png")