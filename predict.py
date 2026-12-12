import argparse
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torchvision import transforms

from cnn_model import build_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def get_inference_transform() -> transforms.Compose:
    # Image is already padded to a square in pad_to_square() before resizing.
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def pad_to_square(img: Image.Image) -> Image.Image | None:
    w, h = img.size
    if w < 64 or h < 64 or (max(w, h) / max(1, min(w, h)) > 2.5):
        print("Skipped: please provide a clearer, closer image with a less extreme aspect ratio.")
        return None
    side = max(w, h)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


def predict_image(
    img_path: str | Path,
    model: torch.nn.Module,
    classes: list[str],
    transform: transforms.Compose,
    device: torch.device,
    show_logits: bool = True,
    check_threshold: bool = True,
) -> None:
    path = Path(img_path)
    if not path.exists():
        print(f"Missing: {path}")
        return

    with Image.open(path) as raw_img:
        img = raw_img.convert("RGB")

    padded_img = pad_to_square(img)
    if padded_img is None:
        return

    x = transform(padded_img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        k = min(3, len(classes))
        top_probs, top_idxs = torch.topk(probs, k=k, dim=1)
        for p, idx in zip(top_probs[0], top_idxs[0]):
            print(f"  {classes[idx.item()]}: {p.item() * 100:.1f}%")

        if check_threshold:
            top_prob, top_idx = torch.max(probs, dim=1)
            confidence = top_prob.item()
            pred_class = classes[top_idx.item()]
            if confidence < 0.60:
                print(
                    f"Unclear angle or framing ({confidence * 100:.1f}% < 60%) "
                    "— try a clearer, closer side or front combat shot."
                )
            else:
                print(f"Prediction: {pred_class} ({confidence * 100:.1f}%)")

        if show_logits:
            print("Raw logits:", [round(v, 2) for v in logits[0].tolist()])


def collect_images(target: Path) -> list[Path]:
    if not target.exists():
        return []
    if target.is_file():
        return [target] if target.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(
        p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MMA technique prediction on an image or folder.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("sample_images/sample_frame.jpeg"),
        help="Path to a single image or a folder of images (default: samples/sample.jpg)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("mma_cnn.pth"),
        help="Path to trained model weights (default: mma_cnn.pth)",
    )
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights file '{args.weights}' not found. Train with cnn_model.py or provide --weights."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    classes = checkpoint["classes"]

    model = build_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = get_inference_transform()
    targets = collect_images(args.image)

    if not targets:
        print(f"No supported images found at '{args.image}'.")
        return

    for img_path in targets:
        print(f"\n=== {img_path} ===")
        predict_image(img_path, model, classes, transform, device=device)


if __name__ == "__main__":
    main()