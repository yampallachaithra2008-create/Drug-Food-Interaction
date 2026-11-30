import os
import io
import joblib
import numpy as np
import pandas as pd
import shap
import torch
import pytesseract

from PIL import Image, ImageOps, ImageEnhance

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form
)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

from torchvision import transforms


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

MODEL_PATH = os.path.join(
    DATA_DIR,
    "xgboost_model.pkl"
)

FOOD_MAPPING_PATH = os.path.join(
    DATA_DIR,
    "food_mapping.csv"
)

DRUG_MAPPING_PATH = os.path.join(
    DATA_DIR,
    "drug_mapping.csv"
)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Drug-Food Interaction Prediction API",
    description=(
        "Drug-Food Interaction Prediction "
        "using XGBoost, RDKit and SHAP"
    ),
    version="2.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LOAD XGBOOST MODEL
# ============================================================

print("\n==========================================")
print("Loading XGBoost model...")
print("==========================================")

try:

    model = joblib.load(
        MODEL_PATH
    )

    print(
        "XGBoost model loaded successfully!"
    )

except Exception as e:

    print(
        "ERROR loading model:",
        e
    )

    model = None


# ============================================================
# LOAD FOOD MAPPING
# ============================================================

print("\n==========================================")
print("Loading food mapping...")
print("==========================================")

try:

    food_mapping = pd.read_csv(
        FOOD_MAPPING_PATH
    )

    print(
        "Food mapping columns:",
        food_mapping.columns.tolist()
    )

    # Normalize column names
    food_mapping.columns = (
        food_mapping.columns
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Accept different possible column names
    # --------------------------------------------------------

    column_map = {}

    for col in food_mapping.columns:

        normalized = (
            col
            .lower()
            .strip()
        )

        if normalized in [
            "food_name",
            "food",
            "name"
        ]:

            column_map[col] = "Food_Name"

        elif normalized in [
            "compound_name",
            "constituent_name",
            "compound",
            "constituent"
        ]:

            column_map[col] = (
                "Constituent_Name"
            )

        elif normalized in [
            "smiles",
            "smile"
        ]:

            column_map[col] = "SMILES"


    food_mapping = food_mapping.rename(
        columns=column_map
    )


    required_columns = [
        "Food_Name",
        "Constituent_Name",
        "SMILES"
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in food_mapping.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing food mapping columns: "
            f"{missing_columns}"
        )


    # --------------------------------------------------------
    # Clean values
    # --------------------------------------------------------

    food_mapping["Food_Name"] = (
        food_mapping["Food_Name"]
        .astype(str)
        .str.strip()
    )

    food_mapping["Constituent_Name"] = (
        food_mapping["Constituent_Name"]
        .astype(str)
        .str.strip()
    )

    food_mapping["SMILES"] = (
        food_mapping["SMILES"]
        .astype(str)
        .str.strip()
    )


    print(
        "Food mapping loaded successfully!"
    )

    print(
        "Food mapping shape:",
        food_mapping.shape
    )


except Exception as e:

    print(
        "ERROR loading food mapping:",
        e
    )

    food_mapping = pd.DataFrame()


# ============================================================
# LOAD DRUG MAPPING
# ============================================================

print("\n==========================================")
print("Loading drug mapping...")
print("==========================================")

try:

    drug_mapping = pd.read_csv(
        DRUG_MAPPING_PATH
    )

    drug_mapping.columns = (
        drug_mapping.columns
        .astype(str)
        .str.strip()
    )

    drug_mapping["Name"] = (
        drug_mapping["Name"]
        .astype(str)
        .str.strip()
    )

    drug_mapping["SMILES"] = (
        drug_mapping["SMILES"]
        .astype(str)
        .str.strip()
    )

    print(
        "Drug mapping loaded:",
        drug_mapping.shape
    )


except Exception as e:

    print(
        "ERROR loading drug mapping:",
        e
    )

    drug_mapping = pd.DataFrame()


# ============================================================
# MORGAN FINGERPRINT GENERATOR
# ============================================================

generator = (
    rdFingerprintGenerator
    .GetMorganGenerator(
        radius=2,
        fpSize=2048
    )
)


# ============================================================
# FEATURE NAMES
# ============================================================

food_feature_names = [
    f"food_fp_{i}"
    for i in range(2048)
]

drug_feature_names = [
    f"drug_fp_{i}"
    for i in range(2048)
]

FEATURE_NAMES = (
    food_feature_names +
    drug_feature_names
)


# ============================================================
# FOOD IMAGE MODEL
# ============================================================

print("\n==========================================")
print("Loading food image recognition model...")
print("==========================================")

try:

    FOOD_WEIGHTS = (
        ResNet50_Weights.DEFAULT
    )

    food_model = resnet50(
        weights=FOOD_WEIGHTS
    )

    food_model.eval()

    food_transform = (
        FOOD_WEIGHTS.transforms()
    )

    food_classes = (
        FOOD_WEIGHTS
        .meta["categories"]
    )

    print(
        "Food image model loaded successfully!"
    )

except Exception as e:

    print(
        "ERROR loading food image model:",
        e
    )

    food_model = None
    food_transform = None
    food_classes = []


# ============================================================
# REQUEST MODEL
# ============================================================

class DFIRequest(BaseModel):

    food: str
    drug: str


# ============================================================
# FIND FOOD
# ============================================================

def find_food(food_name: str):

    if food_mapping.empty:

        return pd.DataFrame()

    food_name = (
        food_name
        .strip()
        .lower()
    )

    matches = food_mapping[
        food_mapping["Food_Name"]
        .str.lower()
        == food_name
    ]

    return matches


# ============================================================
# FIND DRUG
# ============================================================

def find_drug(drug_name: str):

    if drug_mapping.empty:

        return None

    drug_name = (
        drug_name
        .strip()
        .lower()
    )


    # Direct match
    matches = drug_mapping[
        drug_mapping["Name"]
        .str.lower()
        == drug_name
    ]

    if not matches.empty:

        return matches.iloc[0]


    # Dilaudid alias
    if drug_name == "dilaudid":

        matches = drug_mapping[
            drug_mapping["Name"]
            .str.lower()
            == "hydromorphone"
        ]

        if not matches.empty:

            return matches.iloc[0]


    return None


# ============================================================
# GENERATE FINGERPRINT
# ============================================================

def generate_fingerprint(
    smiles: str
):

    mol = Chem.MolFromSmiles(
        str(smiles)
    )

    if mol is None:

        return None


    fingerprint = (
        generator.GetFingerprint(
            mol
        )
    )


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
# GENERATE FEATURES
# ============================================================

def generate_features(
    food_smiles: str,
    drug_smiles: str
):

    food_fp = generate_fingerprint(
        food_smiles
    )

    drug_fp = generate_fingerprint(
        drug_smiles
    )


    if food_fp is None:

        raise ValueError(
            "Invalid food SMILES."
        )


    if drug_fp is None:

        raise ValueError(
            "Invalid drug SMILES."
        )


    features = np.concatenate(
        [
            food_fp,
            drug_fp
        ]
    )


    return features


# ============================================================
# SHAP EXPLANATION
# ============================================================

def get_shap_values(
    features
):

    try:

        explainer = shap.TreeExplainer(
            model
        )


        feature_array = np.array(
            features,
            dtype=np.float32
        ).reshape(
            1,
            -1
        )


        shap_values = (
            explainer.shap_values(
                feature_array
            )
        )


        # ----------------------------------------------------
        # Handle different SHAP versions
        # ----------------------------------------------------

        if isinstance(
            shap_values,
            list
        ):

            values = (
                shap_values[-1][0]
            )

        else:

            values = np.array(
                shap_values
            )


            if values.ndim == 2:

                values = values[0]

            elif values.ndim == 3:

                values = (
                    values[0, :, -1]
                )


        explanations = []


        for index, value in enumerate(
            values
        ):

            explanations.append(
                {
                    "feature":
                        FEATURE_NAMES[index],

                    "shap_value":
                        float(value)
                }
            )


        explanations.sort(
            key=lambda x:
                abs(x["shap_value"]),
            reverse=True
        )


        return explanations[:10]


    except Exception as e:

        print(
            "SHAP error:",
            e
        )

        return []


# ============================================================
# CLASS LABEL
# ============================================================

def get_class_label(
    prediction
):

    if int(prediction) == 1:

        return "Positive Interaction"

    return "Negative Interaction"


# ============================================================
# RUN PREDICTION
# ============================================================

def run_prediction(
    food_name: str,
    drug_name: str
):

    if model is None:

        raise HTTPException(
            status_code=500,
            detail=(
                "XGBoost model is not loaded."
            )
        )


    food_name = (
        food_name
        .strip()
    )

    drug_name = (
        drug_name
        .strip()
    )


    if not food_name:

        raise HTTPException(
            status_code=400,
            detail="Food name is required."
        )


    if not drug_name:

        raise HTTPException(
            status_code=400,
            detail="Drug name is required."
        )


    # ========================================================
    # FIND FOOD
    # ========================================================

    food_matches = find_food(
        food_name
    )


    if food_matches.empty:

        raise HTTPException(
            status_code=404,
            detail=(
                f"Food '{food_name}' "
                "was not found in the food mapping."
            )
        )


    # ========================================================
    # FIND DRUG
    # ========================================================

    drug_row = find_drug(
        drug_name
    )


    if drug_row is None:

        raise HTTPException(
            status_code=404,
            detail=(
                f"Drug '{drug_name}' "
                "was not found in the drug mapping."
            )
        )


    matched_drug = (
        drug_row["Name"]
    )

    drug_smiles = (
        drug_row["SMILES"]
    )


    # ========================================================
    # PROCESS FOOD COMPOUNDS
    # ========================================================

    results = []

    positive_count = 0
    negative_count = 0


    for _, food_row in (
        food_matches.iterrows()
    ):

        food_compound = (
            food_row[
                "Constituent_Name"
            ]
        )

        food_smiles = (
            food_row["SMILES"]
        )


        try:

            # ------------------------------------------------
            # FEATURES
            # ------------------------------------------------

            features = generate_features(
                food_smiles,
                drug_smiles
            )


            feature_array = np.array(
                features,
                dtype=np.float32
            ).reshape(
                1,
                -1
            )


            # ------------------------------------------------
            # PREDICTION
            # ------------------------------------------------

            prediction = int(
                model.predict(
                    feature_array
                )[0]
            )


            # ------------------------------------------------
            # PROBABILITY
            # ------------------------------------------------

            probabilities = (
                model.predict_proba(
                    feature_array
                )[0]
            )


            negative_probability = (
                float(probabilities[0])
            )

            positive_probability = (
                float(probabilities[1])
            )


            # ------------------------------------------------
            # COUNTS
            # ------------------------------------------------

            if prediction == 1:

                positive_count += 1

            else:

                negative_count += 1


            # ------------------------------------------------
            # CLASS LABEL
            # ------------------------------------------------

            class_label = (
                get_class_label(
                    prediction
                )
            )


            # ------------------------------------------------
            # SHAP
            # ------------------------------------------------

            shap_explanation = (
                get_shap_values(
                    features
                )
            )


            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            results.append(
                {
                    "food_compound":
                        food_compound,

                    "prediction":
                        prediction,

                    "class_label":
                        class_label,

                    "positive_probability":
                        positive_probability,

                    "negative_probability":
                        negative_probability,

                    "model_probability":
                        positive_probability
                        if prediction == 1
                        else negative_probability,

                    "shap":
                        shap_explanation
                }
            )


        except Exception as e:

            print(
                f"Error processing "
                f"{food_compound}: {e}"
            )


    # ========================================================
    # CHECK RESULTS
    # ========================================================

    if not results:

        raise HTTPException(
            status_code=500,
            detail=(
                "No valid food constituents "
                "could be processed."
            )
        )


    # ========================================================
    # OVERALL PREDICTION
    # ========================================================

    if positive_count > negative_count:

        overall_prediction = (
            "Positive Interaction"
        )

    elif negative_count > positive_count:

        overall_prediction = (
            "Negative Interaction"
        )

    else:

        overall_prediction = (
            "Mixed Interaction"
        )


    # ========================================================
    # RESPONSE
    # ========================================================

    return {

        "food":
            food_name,

        "drug":
            drug_name,

        "matched_drug":
            matched_drug,

        "number_of_compounds":
            len(results),

        "positive_count":
            positive_count,

        "negative_count":
            negative_count,

        "overall_prediction":
            overall_prediction,

        "prediction":
            overall_prediction,

        "results":
            results
    }


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "message":
            "Drug-Food Interaction Prediction API is running"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {

        "status":
            "healthy",

        "model_loaded":
            model is not None,

        "food_mapping_loaded":
            not food_mapping.empty,

        "drug_mapping_loaded":
            not drug_mapping.empty,

        "food_image_model_loaded":
            food_model is not None
    }


# ============================================================
# TEXT + TEXT
# ============================================================

@app.post("/predict")
def predict_interaction(
    request: DFIRequest
):

    return run_prediction(
        request.food,
        request.drug
    )


# ============================================================
# FOOD IMAGE RECOGNITION
# ============================================================

def recognize_food_image(
    image: Image.Image
):

    if food_model is None:

        raise HTTPException(
            status_code=500,
            detail=(
                "Food image recognition model "
                "is not loaded."
            )
        )


    image_tensor = (
        food_transform(
            image
        )
        .unsqueeze(0)
    )


    with torch.no_grad():

        output = (
            food_model(
                image_tensor
            )
        )


        probabilities = (
            torch.nn.functional.softmax(
                output,
                dim=1
            )[0]
        )


        confidence, class_index = (
            torch.max(
                probabilities,
                dim=0
            )
        )


    detected_food = (
        food_classes[
            class_index.item()
        ]
    )


    confidence_percent = (
        float(
            confidence.item()
        ) * 100
    )


    return (
        detected_food,
        confidence_percent
    )


# ============================================================
# DRUG OCR
# ============================================================

def recognize_drug_image(
    image: Image.Image
):

    width, height = (
        image.size
    )


    # --------------------------------------------------------
    # Crop the central package region
    # --------------------------------------------------------

    left = int(
        width * 0.15
    )

    top = int(
        height * 0.15
    )

    right = int(
        width * 0.80
    )

    bottom = int(
        height * 0.56
    )


    cropped = image.crop(
        (
            left,
            top,
            right,
            bottom
        )
    )


    # --------------------------------------------------------
    # Grayscale
    # --------------------------------------------------------

    gray = ImageOps.grayscale(
        cropped
    )


    # --------------------------------------------------------
    # Contrast
    # --------------------------------------------------------

    gray = (
        ImageEnhance.Contrast(
            gray
        )
        .enhance(2.0)
    )


    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    gray = gray.resize(
        (
            gray.width * 3,
            gray.height * 3
        )
    )


    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    ocr_text = (
        pytesseract.image_to_string(
            gray,
            config="--oem 3 --psm 6"
        )
    )


    print("\n========== OCR TEXT ==========")
    print(ocr_text)
    print("================================")


    # --------------------------------------------------------
    # Match drug name
    # --------------------------------------------------------

    detected_drug = None


    drug_names = sorted(
        drug_mapping["Name"]
        .dropna()
        .astype(str)
        .unique(),
        key=len,
        reverse=True
    )


    ocr_lower = (
        ocr_text
        .lower()
    )


    for drug_name in drug_names:

        drug_lower = (
            drug_name
            .lower()
            .strip()
        )


        if drug_lower in ocr_lower:

            detected_drug = (
                drug_name
            )

            break


    return (
        detected_drug,
        ocr_text
    )


# ============================================================
# FOOD IMAGE + DRUG TEXT
# ============================================================

@app.post(
    "/predict-from-food-image"
)
async def predict_from_food_image(

    food_image: UploadFile = File(...),

    drug: str = Form(...)
):

    # --------------------------------------------------------
    # Read food image
    # --------------------------------------------------------

    try:

        contents = (
            await food_image.read()
        )

        image = (
            Image.open(
                io.BytesIO(contents)
            )
            .convert("RGB")
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not read food image: "
                f"{str(e)}"
            )
        )


    # --------------------------------------------------------
    # Recognize food
    # --------------------------------------------------------

    (
        detected_food,
        recognition_confidence
    ) = recognize_food_image(
        image
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction_result = (
        run_prediction(
            detected_food,
            drug
        )
    )


    # --------------------------------------------------------
    # Add image information
    # --------------------------------------------------------

    prediction_result[
        "input_mode"
    ] = "food_image"

    prediction_result[
        "detected_food"
    ] = detected_food

    prediction_result[
        "recognition_confidence"
    ] = recognition_confidence

    prediction_result[
        "uploaded_filename"
    ] = food_image.filename


    return prediction_result


# ============================================================
# FOOD TEXT + DRUG IMAGE
# ============================================================

@app.post(
    "/predict-from-drug-image"
)
async def predict_from_drug_image(

    food: str = Form(...),

    drug_image: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Read drug image
    # --------------------------------------------------------

    try:

        contents = (
            await drug_image.read()
        )

        image = (
            Image.open(
                io.BytesIO(contents)
            )
            .convert("RGB")
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not read drug image: "
                f"{str(e)}"
            )
        )


    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    (
        detected_drug,
        ocr_text
    ) = recognize_drug_image(
        image
    )


    if detected_drug is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Drug name could not be detected "
                "from the uploaded drug image."
            )
        )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction_result = (
        run_prediction(
            food,
            detected_drug
        )
    )


    # --------------------------------------------------------
    # Add image information
    # --------------------------------------------------------

    prediction_result[
        "input_mode"
    ] = "drug_image"

    prediction_result[
        "detected_drug"
    ] = detected_drug

    prediction_result[
        "uploaded_filename"
    ] = drug_image.filename


    return prediction_result


# ============================================================
# BOTH FOOD IMAGE + DRUG IMAGE
# ============================================================

@app.post(
    "/predict-from-both-images"
)
async def predict_from_both_images(

    food_image: UploadFile = File(...),

    drug_image: UploadFile = File(...)
):

    # ========================================================
    # FOOD IMAGE
    # ========================================================

    try:

        food_contents = (
            await food_image.read()
        )

        food_pil = (
            Image.open(
                io.BytesIO(
                    food_contents
                )
            )
            .convert("RGB")
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not read food image: "
                f"{str(e)}"
            )
        )


    # ========================================================
    # FOOD RECOGNITION
    # ========================================================

    (
        detected_food,
        recognition_confidence
    ) = recognize_food_image(
        food_pil
    )


    print(
        "\nDetected food:",
        detected_food
    )

    print(
        "Food confidence:",
        recognition_confidence
    )


    # ========================================================
    # DRUG IMAGE
    # ========================================================

    try:

        drug_contents = (
            await drug_image.read()
        )

        drug_pil = (
            Image.open(
                io.BytesIO(
                    drug_contents
                )
            )
            .convert("RGB")
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not read drug image: "
                f"{str(e)}"
            )
        )


    # ========================================================
    # DRUG OCR
    # ========================================================

    (
        detected_drug,
        ocr_text
    ) = recognize_drug_image(
        drug_pil
    )


    print(
        "\nDetected drug:",
        detected_drug
    )


    # ========================================================
    # DRUG NOT FOUND
    # ========================================================

    if detected_drug is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Drug name could not be detected "
                "from the uploaded drug image."
            )
        )


    # ========================================================
    # RUN DFI PREDICTION
    # ========================================================

    prediction_result = (
        run_prediction(
            detected_food,
            detected_drug
        )
    )


    # ========================================================
    # ADD BOTH IMAGE INFORMATION
    # ========================================================

    prediction_result[
        "input_mode"
    ] = "both_images"


    prediction_result[
        "detected_food"
    ] = detected_food


    prediction_result[
        "recognition_confidence"
    ] = recognition_confidence


    prediction_result[
        "detected_drug"
    ] = detected_drug


    prediction_result[
        "food_uploaded_filename"
    ] = food_image.filename


    prediction_result[
        "drug_uploaded_filename"
    ] = drug_image.filename


    return prediction_result