
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Load CLIP model
print("Loading CLIP model...")

model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

print("CLIP model loaded successfully!")

# Food categories to test
food_names = [
    "spinach",
    "avocado",
    "tomato",
    "cucumber",
    "broccoli",
    "bell pepper",
    "lemon",
    "cabbage",
    "banana",
    "apple"
]

# Image path
image_path = input("Enter the complete food image path: ").strip().strip('"')

# Read image
image = Image.open(image_path).convert("RGB")

# Prepare descriptions
descriptions = [
    f"a photograph of fresh {food}"
    for food in food_names
]

# Process image and text
inputs = processor(
    text=descriptions,
    images=image,
    return_tensors="pt",
    padding=True
)

# Predict
with torch.no_grad():
    outputs = model(**inputs)

probabilities = outputs.logits_per_image.softmax(dim=1)[0]

# Sort predictions
top_results = torch.topk(probabilities, k=5)

print("\n========== CLIP FOOD PREDICTIONS ==========")

for score, index in zip(
    top_results.values,
    top_results.indices
):
    print(
        f"{food_names[index.item()]}: "
        f"{score.item() * 100:.2f}%"
    )

print("===========================================")
