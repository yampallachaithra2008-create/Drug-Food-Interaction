import pandas as pd

# ============================================================
# 1. LOAD THE DRUG DATABASE
# ============================================================

# The actual column headings are on the second row.
df = pd.read_excel(
    "data/S2. Drug_Database_334_observations.xlsx",
    header=1
)

print("Drug database loaded successfully!")
print("Original shape:", df.shape)
print("Columns:", df.columns.tolist())


# ============================================================
# 2. KEEP ONLY THE REQUIRED COLUMNS
# ============================================================

mapping = df[["ID", "Name", "SMILES"]].copy()


# ============================================================
# 3. REMOVE INVALID ROWS
# ============================================================

mapping = mapping.dropna(
    subset=["Name", "SMILES"]
)


# ============================================================
# 4. CLEAN DRUG NAMES
# ============================================================

mapping["Name"] = (
    mapping["Name"]
    .astype(str)
    .str.strip()
)


# ============================================================
# 5. REMOVE DUPLICATE DRUG NAMES
# ============================================================

mapping = mapping.drop_duplicates(
    subset=["Name"],
    keep="first"
)


# ============================================================
# 6. ADD DILAUDID ALIAS
# ============================================================

# The interaction dataset uses the name "dilaudid".
# The drug database contains the same drug as "Hydromorphone".
#
# Therefore:
#
# dilaudid → Hydromorphone → same SMILES
#
# We add "dilaudid" only as a lookup alias.
# This does NOT add a new training drug.

hydromorphone = mapping[
    mapping["Name"].str.lower() == "hydromorphone"
].copy()

if not hydromorphone.empty:

    dilaudid = hydromorphone.copy()

    # Change only the lookup name.
    # ID and SMILES remain the same.
    dilaudid["Name"] = "dilaudid"

    # Add the alias to the mapping table.
    mapping = pd.concat(
        [mapping, dilaudid],
        ignore_index=True
    )

    print("\nAlias added successfully:")
    print("dilaudid → Hydromorphone")

else:
    print("\nWARNING: Hydromorphone was not found!")
    print("Dilaudid alias was NOT added.")


# ============================================================
# 7. SAVE THE DRUG MAPPING
# ============================================================

output_file = "data/drug_mapping.csv"

mapping.to_csv(
    output_file,
    index=False
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\n========== DRUG MAPPING ==========")

print("Number of drug records:", len(mapping))

print("Saved to:", output_file)


print("\nFirst 10 drugs:")

print(
    mapping[
        ["Name", "SMILES"]
    ].head(10)
)


# ============================================================
# 9. VERIFY DILAUDID
# ============================================================

print("\n========== DILAUDID CHECK ==========")

dilaudid_check = mapping[
    mapping["Name"].str.lower() == "dilaudid"
]

if not dilaudid_check.empty:

    print("Dilaudid found successfully!")

    print(
        dilaudid_check[
            ["ID", "Name", "SMILES"]
        ].to_string(index=False)
    )

else:

    print("Dilaudid was NOT found!")