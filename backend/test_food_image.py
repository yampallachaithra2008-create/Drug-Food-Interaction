from PIL import Image
import torch
from torchvision import models, transforms

# --------------------------------------------------
# 1. IMAGE PATH
# --------------------------------------------------

image_path = input("Enter the food image path: ").strip().strip('"')

try:
    image = Image.open(image_path).convert("RGB")

    print("\nImage loaded successfully.")
    print("Image size:", image.size)

except Exception as e:
    print("\nCould not open image:")
    print(e)
    exit()


# --------------------------------------------------
# 2. LOAD PRE-TRAINED FOOD/IMAGE CLASSIFICATION MODEL
# --------------------------------------------------

print("\nLoading image recognition model...")

weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 3. PREPROCESS IMAGE
# --------------------------------------------------

preprocess = weights.transforms()

input_tensor = preprocess(image)
input_batch = input_tensor.unsqueeze(0)


# --------------------------------------------------
# 4. PREDICT
# --------------------------------------------------

with torch.no_grad():
    output = model(input_batch)

probabilities = torch.nn.functional.softmax(output[0], dim=0)

# Get top 5 predictions
top_probabilities, top_indices = torch.topk(probabilities, 5)


# --------------------------------------------------
# 5. GET CLASS NAMES
# --------------------------------------------------

categories = weights.meta["categories"]


print("\n========== FOOD IMAGE PREDICTION ==========")

for probability, index in zip(top_probabilities, top_indices):

    class_name = categories[index.item()]
    confidence = probability.item() * 100

    print(
        f"{class_name}: {confidence:.2f}%"
    )

print("===========================================")


# --------------------------------------------------
# 6. BEST PREDICTION
# --------------------------------------------------

best_index = top_indices[0].item()
best_prediction = categories[best_index]
best_probability = probabilities[best_index].item() * 100

print("\n========== DETECTED FOOD ==========")
print("Detected Food:", best_prediction)
print(f"Confidence: {best_probability:.2f}%")
print("===================================")