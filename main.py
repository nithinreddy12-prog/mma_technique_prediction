import json
import os
from pathlib import Path
import random
import shutil
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

COCO_DIR = Path("final_mma_set.v8i.coco/train")
JSON_PATH = COCO_DIR / "_annotations.coco.json"
DATASET_DIR = Path("cnn_dataset")
SPLIT_DIR = Path("cnn_split")


def preprocess(image: Image.Image) -> np.ndarray:
    width, height = image.size
    scale = 128 / max(width, height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized_image = image.resize((new_width, new_height))
    canvas = Image.new("RGB", (128, 128), (0, 0, 0))
    paste_x = (128 - new_width) // 2
    paste_y = (128 - new_height) // 2
    canvas.paste(resized_image, (paste_x, paste_y))

    return np.array(canvas, dtype=np.float32) / 255.0


def main() -> None:
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Annotation file not found: {JSON_PATH}")

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    for folder in (DATASET_DIR, SPLIT_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    category_map = {cat["id"]: cat["name"] for cat in data["categories"]}
    image_map = {img["id"]: img["file_name"] for img in data["images"]}

    images = []
    labels = []

    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]

        if image_id not in image_map or category_id not in category_map:
            continue

        file_name = image_map[image_id]
        technique = category_map[category_id]
        image_path = COCO_DIR / file_name

        if not image_path.exists():
            continue

        x, y, width, height = annotation["bbox"]

        with Image.open(image_path) as raw_img:
            rgb_img = raw_img.convert("RGB")
            img_w, img_h = rgb_img.size

            left = max(0, int(round(x)))
            top = max(0, int(round(y)))
            right = min(img_w, int(round(x + width)))
            bottom = min(img_h, int(round(y + height)))

            if right <= left or bottom <= top:
                continue

            crop = rgb_img.crop((left, top, right, bottom))

        processed = preprocess(crop)
        images.append(processed)
        labels.append(technique)

        stem, ext = os.path.splitext(file_name)
        ext = ext if ext else ".jpg"
        save_name = f"{stem}-{annotation['id']}{ext}"

        class_out_dir = DATASET_DIR / technique
        class_out_dir.mkdir(parents=True, exist_ok=True)
        crop.save(class_out_dir / save_name)

    if not labels:
        raise RuntimeError("No valid cropped images were generated. Check paths and annotations.")

    classes = sorted(set(labels))
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    idx_to_label = {idx: cls_name for cls_name, idx in label_to_idx.items()}

    print(f"Total crops: {len(labels)} | Classes ({len(classes)}): {classes}")

    splits = ["train", "validation", "test"]
    for split in splits:
        for technique in classes:
            (SPLIT_DIR / split / technique).mkdir(parents=True, exist_ok=True)

    counts = {split: {} for split in splits}

    for technique in classes:
        src_dir = DATASET_DIR / technique
        files = sorted(f for f in os.listdir(src_dir) if (src_dir / f).is_file())
        random.shuffle(files)

        n = len(files)
        train_count = int(n * 0.60)
        valid_count = int(n * 0.20)
        if n >= 3 and valid_count == 0:
            valid_count = 1
        if train_count + valid_count > n:
            valid_count = max(0, n - train_count)

        train_files = files[:train_count]
        valid_files = files[train_count : train_count + valid_count]
        test_files = files[train_count + valid_count :]

        split_map = {
            "train": train_files,
            "validation": valid_files,
            "test": test_files,
        }

        for split_name, split_files in split_map.items():
            counts[split_name][technique] = len(split_files)
            for fname in split_files:
                shutil.copy2(src_dir / fname, SPLIT_DIR / split_name / technique / fname)

    print("Train counts:", counts["train"])
    print("Validation counts:", counts["validation"])
    print("Test counts:", counts["test"])

    X_train, y_train = [], []
    for technique in classes:
        t_dir = SPLIT_DIR / "train" / technique
        for fname in sorted(os.listdir(t_dir)):
            with Image.open(t_dir / fname) as g:
                X_train.append(preprocess(g.convert("RGB")))
                y_train.append(label_to_idx[technique])

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)

    if len(X_train) > 0:
        fig, axes = plt.subplots(3, 3, figsize=(8, 8))
        sample_count = min(9, len(X_train))
        chosen = np.random.choice(len(X_train), size=sample_count, replace=False)

        for ax, idx in zip(axes.flat, chosen):
            ax.imshow(X_train[idx])
            ax.set_title(idx_to_label[int(y_train[idx])], fontsize=9)
            ax.axis("off")

        for ax in axes.flat[sample_count:]:
            ax.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()