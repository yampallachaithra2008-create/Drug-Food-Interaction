import pandas as pd
import glob

# Find the original interaction dataset
files = glob.glob("data/*9292*.xlsx")

if not files:
    print("ERROR: Original interaction dataset not found.")
else:
    df = pd.read_excel(files[0])

    print("Original dataset loaded:", files[0])
    print("Dataset shape:", df.shape)

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Check for drug-food pairs with conflicting labels
    pair_columns = ["Food constituents", "Drug constituents"]

    pair_labels = df.groupby(pair_columns)["LABEL"].nunique()

    conflicting_pairs = pair_labels[pair_labels > 1]

    print("\nNumber of conflicting drug-food pairs:", len(conflicting_pairs))

    if len(conflicting_pairs) > 0:
        print("\nConflicting pairs and their records:")

        conflict_index = conflicting_pairs.index

        if len(pair_columns) == 2:
            for pair in conflict_index:
                food, drug = pair

                records = df[
                    (df["Food constituents"] == food) &
                    (df["Drug constituents"] == drug)
                ]

                print("\nFood:", food)
                print("Drug:", drug)
                print(records[["Food constituents", "Drug constituents", "LABEL", "Interactions"]])