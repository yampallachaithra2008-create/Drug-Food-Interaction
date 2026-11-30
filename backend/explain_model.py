import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load the trained XGBoost model
model = joblib.load("data/xgboost_model.pkl")

# Load a sample of the test data
X_test = pd.read_csv("data/X_test.csv")

# Use a smaller sample to make SHAP computation faster
X_sample = X_test.sample(n=min(100, len(X_test)), random_state=42)

print("XGBoost model loaded successfully!")
print("SHAP version:", shap.__version__)
print("Sample shape:", X_sample.shape)

# Create the SHAP TreeExplainer
explainer = shap.TreeExplainer(model)

print("\nCalculating SHAP values...")

# Calculate SHAP values
shap_values = explainer(X_sample)

print("SHAP values calculated successfully!")

# Display a summary plot
print("\nGenerating SHAP summary plot...")

shap.summary_plot(
    shap_values,
    X_sample,
    max_display=20,
    show=False
)

plt.tight_layout()
plt.savefig("data/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSHAP summary plot saved to data/shap_summary.png")

# Generate a local explanation for the first sample
print("\nGenerating explanation for one prediction...")

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig("data/shap_waterfall.png", dpi=300, bbox_inches="tight")
plt.close()

print("SHAP waterfall plot saved to data/shap_waterfall.png")

print("\n====================================")
print("SHAP EXPLANATION COMPLETED!")
print("====================================")