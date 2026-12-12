# MMA Technique Classification (CNN)

A PyTorch image classification project using a transfer-learned **ResNet-18** model to classify combat sports / MMA techniques from cropped images and video frames.

Built as a learning project while studying Computer Science (AI & ML), focusing on data preparation from COCO annotations, consistent preprocessing between training and inference, and documenting real model limitations instead of hiding them.

## Project Structure

```text
mma_technique_prediction/
├── main.py              # Crops bounding boxes from COCO annotations and creates train/val/test splits
├── cnn_model.py         # Defines SquarePad/transforms, builds ResNet-18, trains, and saves mma_cnn.pth
├── predict.py           # CLI inference script with square padding, confidence threshold, and top-k output
├── requirements.txt     # Python dependencies
├── sample_images/       # Sample images for quick local testing
└── .gitignore           # Excludes raw/split datasets, cache, and loose local test frames
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

*(Note: Training with `ResNet18_Weights.DEFAULT` downloads pretrained ImageNet weights on the first run.)*

## How to Run

### 1. Prepare Dataset Splits
Place your COCO dataset folder at `final_mma_set.v8i.coco/train` with `_annotations.coco.json`, then run:

```bash
python main.py
```

This crops annotated bounding boxes into `cnn_dataset/` and splits them into `cnn_split/` (`train`, `validation`, `test`).

### 2. Train the Model
```bash
python cnn_model.py
```

Trains a `ResNet-18` classifier (`128x128` square-padded inputs) and saves the checkpoint to `mma_cnn.pth`.

### 3. Run Inference
Run on the default sample image:

```bash
python predict.py
```

Or pass a specific image or folder:

```bash
python predict.py --image sample_images/sample_strike.jpg
```

## Known Limitations & What I Learned

* **Closed-set classification (no neutral/guard class):** The dataset only contains technique labels, so softmax forces probabilities to sum to 100% across those classes. Standing or guard frames with no strike thrown still get mapped to the closest visual match (such as a punch stance).
* **Single-frame ambiguity:** Static images miss temporal motion cues, so similar-looking postures or mid-motion frames (like knee vs. teep or strike transitions) can get low confidence or split probabilities.
* **Train/val/test split granularity:** Crops are currently split at the cropped-file level; grouping by source frame/image ID is a good next step to prevent near-duplicate leakage across splits.

## Future Improvements

* Add a `neutral` / `guard` class or tune confidence/entropy rejection so non-striking frames aren't forced into a technique label.
* Group dataset splits by source video/frame ID before splitting.
* Experiment with data augmentation (horizontal flips with stance awareness, color jitter) and multi-frame/temporal context.