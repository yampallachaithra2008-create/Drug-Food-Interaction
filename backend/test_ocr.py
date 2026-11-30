import pytesseract
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance


# --------------------------------------------------
# 1. GET IMAGE PATH
# --------------------------------------------------

image_path = input("Enter the drug image path: ").strip().strip('"')


# --------------------------------------------------
# 2. LOAD IMAGE
# --------------------------------------------------

try:
    image = Image.open(image_path)
    print("\nImage loaded successfully.")
    print("Image size:", image.size)

except Exception as e:
    print("\nCould not open image:")
    print(e)
    exit()


# --------------------------------------------------
# 3. CROP MEDICINE BOX
# --------------------------------------------------

width, height = image.size

left = int(width * 0.15)
top = int(height * 0.15)
right = int(width * 0.80)
bottom = int(height * 0.56)

cropped = image.crop(
    (left, top, right, bottom)
)


# --------------------------------------------------
# 4. PREPROCESS
# --------------------------------------------------

gray = ImageOps.grayscale(cropped)

gray = ImageEnhance.Contrast(gray).enhance(2.0)

gray = gray.resize(
    (gray.width * 3, gray.height * 3)
)


# --------------------------------------------------
# 5. OCR
# --------------------------------------------------

text = pytesseract.image_to_string(
    gray,
    config="--oem 3 --psm 6"
)


print("\n========== OCR TEXT ==========")
print(text)
print("================================")


# --------------------------------------------------
# 6. LOAD DRUG MAPPING
# --------------------------------------------------

mapping_path = "data/drug_mapping.csv"

try:

    drug_mapping = pd.read_csv(mapping_path)

    print("\nDrug mapping loaded.")
    print("Number of drugs:", len(drug_mapping))

except Exception as e:

    print("\nCould not load drug mapping:")
    print(e)
    exit()


# --------------------------------------------------
# 7. FIND DRUG NAME INSIDE OCR TEXT
# --------------------------------------------------

ocr_text = text.lower()

detected_drug = None

# Check longer names first
drug_names = sorted(
    drug_mapping["Name"].dropna().astype(str).unique(),
    key=len,
    reverse=True
)

for drug in drug_names:

    drug_lower = drug.lower().strip()

    if drug_lower in ocr_text:

        detected_drug = drug
        break


# --------------------------------------------------
# 8. FINAL RESULT
# --------------------------------------------------

print("\n========== DRUG DETECTION ==========")

if detected_drug:

    print("Detected Drug:", detected_drug)

else:

    print("Drug name could not be matched.")

print("====================================")