import pandas as pd

df = pd.read_csv("data/food_name_compound_smiles_cleaned.csv")

food = input("Enter food name: ").strip().lower()

matches = df[
    df["food_name"].str.lower() == food
]

if matches.empty:
    print("Food not found.")
else:
    print("\nFood found!")
    print(matches[["food_name", "compound_name", "smiles"]].to_string(index=False))