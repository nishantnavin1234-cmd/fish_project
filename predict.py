import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import json

# Load classes
with open("fish_classes.json", "r") as f:
    classes = json.load(f)

# Load model
model = models.mobilenet_v3_small(pretrained=False)
model.classifier[3] = nn.Linear(1024, len(classes))

model.load_state_dict(torch.load("fish_classifier.pth", map_location="cpu"))
model.eval()

# Transform (same as validation)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

# Test
print(predict_image("test_fish.jpg"))