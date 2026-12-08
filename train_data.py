
import json
import os
import shutil

import torch
from ultralytics import YOLO


# ----------------------------------
# 1. Configuration
# ----------------------------------

DATASET_DIR = "dataset"            # made by collect_data.py
YOLO_DIR = "yolo_dataset"          # converted copy for YOLO
MODEL_SAVE_PATH = "models/object_model.pt"

EPOCHS = 50
IMAGE_SIZE = 640

# Use the Mac's GPU (Apple Silicon) if available
if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


# ----------------------------------
# 2. Load dataset
# ----------------------------------

with open(os.path.join(DATASET_DIR, "train", "labels.json")) as f:
    train_labels = json.load(f)

with open(os.path.join(DATASET_DIR, "validation", "labels.json")) as f:
    validation_labels = json.load(f)

print("Dataset loaded successfully!")

print("Train images:", len(train_labels["images"]))
print("Validation images:", len(validation_labels["images"]))

# Object names, without "background" (id 0)
categories = sorted(
    [c for c in train_labels["categories"] if c["id"] != 0],
    key=lambda c: c["id"]
)

object_names = [c["name"] for c in categories]

print("\nObject distribution:")

for category in categories:

    count = sum(
        1 for a in train_labels["annotations"] + validation_labels["annotations"]
        if a["category_id"] == category["id"]
    )

    print(f"{category['name']}: {count}")


# ----------------------------------
# 3. Check dataset
# ----------------------------------

if len(object_names) < 1:
    raise ValueError(
        "No objects found. Run collect_data.py first"
    )

if len(validation_labels["images"]) == 0:
    raise ValueError(
        "Validation set is empty. Collect more photos"
    )


# ----------------------------------
# 4. Convert to YOLO format
# ----------------------------------
# YOLO wants one .txt file per image, one line per box:
#   class_index  x_center  y_center  width  height
# with all values between 0 and 1 (divided by image size).

# COCO category id -> YOLO class index (0, 1, 2 ...)
class_index = {
    c["id"]: i for i, c in enumerate(categories)
}

if os.path.exists(YOLO_DIR):
    shutil.rmtree(YOLO_DIR)

for split, labels, yolo_split in [
    ("train", train_labels, "train"),
    ("validation", validation_labels, "val")
]:

    image_out = os.path.join(YOLO_DIR, "images", yolo_split)
    label_out = os.path.join(YOLO_DIR, "labels", yolo_split)

    os.makedirs(image_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)

    for image in labels["images"]:

        # Copy the photo
        shutil.copy(
            os.path.join(DATASET_DIR, split, "images", image["file_name"]),
            image_out
        )

        lines = []

        for a in labels["annotations"]:

            if a["image_id"] != image["id"]:
                continue

            x, y, w, h = a["bbox"]   # COCO: top-left x, y, width, height

            x_center = (x + w / 2) / image["width"]
            y_center = (y + h / 2) / image["height"]
            box_w = w / image["width"]
            box_h = h / image["height"]

            lines.append(
                f"{class_index[a['category_id']]} "
                f"{x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
            )

        label_file = os.path.splitext(image["file_name"])[0] + ".txt"

        with open(os.path.join(label_out, label_file), "w") as f:
            f.write("\n".join(lines))

# data.yaml tells YOLO where the data is and the object names
with open(os.path.join(YOLO_DIR, "data.yaml"), "w") as f:

    f.write(f"path: {os.path.abspath(YOLO_DIR)}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("names:\n")

    for i, name in enumerate(object_names):
        f.write(f"  {i}: {name}\n")

print("\nConverted to YOLO format:", YOLO_DIR)


# ----------------------------------
# 5. Create YOLO model
# ----------------------------------
# Start from a small YOLO model that already knows how to find
# objects (trained on COCO) and retrain it on our objects.
# This is transfer learning.

model = YOLO("yolo11n.pt")


# ----------------------------------
# 6. Train model
# ----------------------------------

print(f"\nTraining model on {DEVICE}...")

model.train(
    data=os.path.join(YOLO_DIR, "data.yaml"),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=8,
    device=DEVICE,
    project="runs",
    name="object_detection",
    exist_ok=True,
    verbose=False
)


# ----------------------------------
# 7. Evaluate model
# ----------------------------------
# mAP50 = how well the boxes match the real objects (0 to 1)
# precision = of the boxes it drew, how many were correct
# recall = of the real objects, how many it found

best_model = YOLO(model.trainer.best)

metrics = best_model.val(
    data=os.path.join(YOLO_DIR, "data.yaml"),
    imgsz=IMAGE_SIZE,
    device=DEVICE,
    verbose=False
)

print("\nModel Evaluation:")
print(f"mAP50:     {metrics.box.map50 * 100:.2f}%")
print(f"Precision: {metrics.box.mp * 100:.2f}%")
print(f"Recall:    {metrics.box.mr * 100:.2f}%")


# ----------------------------------
# 8. Save trained model
# ----------------------------------

os.makedirs("models", exist_ok=True)

shutil.copy(
    model.trainer.best,
    MODEL_SAVE_PATH
)

print(f"\nModel saved successfully: {MODEL_SAVE_PATH}")
