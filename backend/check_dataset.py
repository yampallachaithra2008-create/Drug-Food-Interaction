import pandas as pd

df = pd.read_excel("data/9292_drug_food_interactions.xlsx")

print("Dataset loaded successfully!")
print()
print("Shape:", df.shape)
print()
print("Columns:")
print(df.columns.tolist())
print()
print("First 5 rows:")
print(df.head())