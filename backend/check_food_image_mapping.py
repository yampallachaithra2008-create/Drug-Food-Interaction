import pandas as pd

# ---------------------------------------------
# 1. LOAD FOOD MAPPING
# ---------------------------------------------

mapping_path = "data/food_mapping.csv"

try:
    food_mapping = pd.read_csv(mapping_path)

    print("\nFood mapping loaded successfully.")
    print("Rows:", len(food_mapping))
    print("Columns:", list(food_mapping.columns))

except Exception as e:
    print("\nCould not load food mapping:")
    print(e)
    exit()


# ---------------------------------------------
# 2. SHOW STRAWBERRY MATCHES
# ---------------------------------------------

detected_food = "strawberry"

print("\n========== FOOD MATCH ==========")

# Find rows containing strawberry
matches = food_mapping[
    food_mapping.astype(str)
    .apply(
        lambda row: row.str.lower().str.contains(
            detected_food,
            na=False
        ).any(),
        axis=1
    )
]

if len(matches) > 0:

    print("Detected food:", detected_food)
    print("Matching rows:", len(matches))

    print("\nMatches:")
    print(matches.to_string(index=False))

else:

    print("No strawberry match found.")

print("================================")