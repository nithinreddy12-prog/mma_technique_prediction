from pathlib import Path
from PIL import Image, ImageOps
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights


class SquarePad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = max(w, h)
        return ImageOps.pad(img, (side, side), color=(0, 0, 0))


def get_transform(include_pad: bool = True) -> transforms.Compose:
    steps = []
    if include_pad:
        steps.append(SquarePad())
    steps.extend([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(steps)


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main() -> None:
    split_dir = Path("cnn_split")
    if not (split_dir / "train").exists():
        raise FileNotFoundError("Missing 'cnn_split/train'. Run main.py first to prepare dataset splits.")

    transform = get_transform(include_pad=True)

    train_dataset = ImageFolder(split_dir / "train", transform=transform)
    valid_dataset = ImageFolder(split_dir / "validation", transform=transform)
    test_dataset = ImageFolder(split_dir / "test", transform=transform)

    num_classes = len(train_dataset.classes)
    print(f"Classes ({num_classes}):", train_dataset.classes)
    img, label = train_dataset[0]
    print("Sample tensor:", img.shape, label)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes, pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    epochs = 15
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))

        model.eval()
        val_correct = 0
        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()

        val_acc = val_correct / max(1, len(valid_dataset))
        print(f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    misclassified = []

    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            for label_t, pred_t in zip(labels, preds):
                idx = label_t.item()
                p_idx = pred_t.item()
                class_total[idx] += 1
                if idx == p_idx:
                    class_correct[idx] += 1
                else:
                    misclassified.append((idx, p_idx))

    test_acc = sum(class_correct) / max(1, len(test_dataset))
    print(f"\nTest Acc: {test_acc:.4f}")

    for i, name in enumerate(test_dataset.classes):
        acc = class_correct[i] / class_total[i] if class_total[i] else 0.0
        print(f"{name:20s}: {class_correct[i]}/{class_total[i]} ({acc:.4f})")

    print(f"\nTotal misclassified: {len(misclassified)}")
    for true_i, pred_i in misclassified:
        print(f"True: {test_dataset.classes[true_i]}  ->  Pred: {test_dataset.classes[pred_i]}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": train_dataset.classes,
        },
        "mma_cnn.pth",
    )
    print("Model saved to mma_cnn.pth!")


if __name__ == "__main__":
    main()

    



    