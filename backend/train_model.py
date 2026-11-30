import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# LOAD TRAINING AND TESTING DATA
# ============================================================

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

print("Training and testing datasets loaded successfully!")

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining labels:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting labels:")
print(pd.Series(y_test).value_counts().sort_index())


# ============================================================
# CREATE XGBOOST MODEL
# ============================================================

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,

    # Binary classification
    objective="binary:logistic",

    eval_metric="logloss",

    random_state=42,
    n_jobs=-1
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n====================================")
print("TRAINING XGBOOST MODEL")
print("====================================")

model.fit(
    X_train,
    y_train
)

print("XGBoost model training completed!")


# ============================================================
# MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# MODEL ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n====================================")
print("XGBOOST MODEL EVALUATION")
print("====================================")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Negative Interaction",
            "Positive Interaction"
        ]
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = "data/xgboost_model.pkl"

joblib.dump(
    model,
    model_path
)


# ============================================================
# SUCCESS MESSAGE
# ============================================================

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY!")
print("====================================")

print(
    "Saved file:",
    model_path
)

print("\nClass mapping:")
print("0 → Negative Interaction")
print("1 → Positive Interaction")