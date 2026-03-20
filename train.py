# =========================
# 1. IMPORTS
# =========================
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import optim
import json

# =========================
# 2. DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =========================
# 3. TRANSFORMS
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# =========================
# 4. LOAD DATASETS (FIXED PATHS)
# =========================
train_dataset = datasets.ImageFolder('data/train', transform=train_transform)
val_dataset   = datasets.ImageFolder('data/val', transform=val_transform)
test_dataset  = datasets.ImageFolder('data/test', transform=val_transform)

print("Classes:", train_dataset.classes)
print("Total Classes:", len(train_dataset.classes))

# =========================
# 5. DATALOADERS (WINDOWS FIX)
# =========================
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=32, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=32, num_workers=0)

# =========================
# 6. LOAD MODEL
# =========================
model = models.mobilenet_v3_small(weights="DEFAULT")

num_classes = len(train_dataset.classes)
model.classifier[3] = nn.Linear(1024, num_classes)

# =========================
# 7. FREEZE FEATURE LAYERS
# =========================
for param in model.features.parameters():
    param.requires_grad = False

model = model.to(device)

# =========================
# 8. LOSS + OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# =========================
# 9. TRAINING
# =========================
for epoch in range(10):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

# =========================
# 10. FINE-TUNING
# =========================
for param in model.parameters():
    param.requires_grad = True

optimizer = optim.Adam(model.parameters(), lr=0.0001)

print("\nStarting Fine-Tuning...\n")

for epoch in range(5):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Fine-Tune Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

# =========================
# 11. VALIDATION
# =========================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nValidation Accuracy: {accuracy:.2f}%")

# =========================
# 12. SAVE MODEL + CLASSES
# =========================
torch.save(model.state_dict(), "model/fish_classifier.pth")

with open("model/fish_classes.json", "w") as f:
    json.dump(train_dataset.classes, f)

print("\nModel and classes saved successfully!")