
import cv2
import json
import os
import time


# ----------------------------------
# 1. Configuration
# ----------------------------------

DATASET_DIR = "dataset"

# Every 5th photo goes to validation (80% train / 20% validation)
VALIDATION_EVERY = 5

for split in ["train", "validation"]:
    os.makedirs(
        os.path.join(DATASET_DIR, split, "images"),
        exist_ok=True
    )


# ----------------------------------
# 2. Label file helpers (COCO format)
# ----------------------------------

def load_labels(split):

    path = os.path.join(DATASET_DIR, split, "labels.json")

    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    # id 0 is always reserved for "background"
    return {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "background"}]
    }


def save_labels(split, data):

    path = os.path.join(DATASET_DIR, split, "labels.json")

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def add_example(data, split, frame, object_name, category_id, box):

    x, y, w, h = box
    height, width = frame.shape[:2]

    image_id = max(
        [img["id"] for img in data["images"]], default=0
    ) + 1

    annotation_id = max(
        [a["id"] for a in data["annotations"]], default=0
    ) + 1

    file_name = f"{object_name}_{image_id}_{int(time.time() * 1000)}.jpg"

    cv2.imwrite(
        os.path.join(DATASET_DIR, split, "images", file_name),
        frame
    )

    data["images"].append({
        "id": image_id,
        "file_name": file_name,
        "width": width,
        "height": height
    })

    # COCO box format: top-left x, top-left y, width, height
    data["annotations"].append({
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [int(x), int(y), int(w), int(h)],
        "area": int(w * h),
        "iscrowd": 0
    })


# ----------------------------------
# 3. Get object name
# ----------------------------------

object_name = input(
    "Enter object name: "
).strip().lower()

if not object_name:
    raise ValueError("Object name cannot be empty")


# ----------------------------------
# 4. Load existing labels
# ----------------------------------

train_labels = load_labels("train")
validation_labels = load_labels("validation")

# Find this object's id, or create a new one.
# train and validation must share the SAME category list.
category_id = None

for category in train_labels["categories"]:
    if category["name"] == object_name:
        category_id = category["id"]

if category_id is None:

    category_id = max(
        c["id"] for c in train_labels["categories"]
    ) + 1

    train_labels["categories"].append(
        {"id": category_id, "name": object_name}
    )

validation_labels["categories"] = list(
    train_labels["categories"]
)


# ----------------------------------
# 5. Open webcam
# ----------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

WINDOW = "Object Data Collection"
saved = 0

print("\nPress S to capture a photo")
print("  -> drag a box around the object, then press ENTER to save")
print("  -> or press C to skip that photo")
print("Press Q to quit")


# ----------------------------------
# 6. Capture webcam frames
# ----------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Draw text on a copy, so the saved photo stays clean
    display = frame.copy()

    cv2.putText(
        display,
        f"Object: {object_name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Samples: {saved}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow(WINDOW, display)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        # Freeze the frame and draw a box
        box = cv2.selectROI(
            WINDOW,
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        x, y, w, h = box

        if w == 0 or h == 0:
            print("Skipped (no box drawn)")
            continue

        # Decide train or validation
        total = (
            len(train_labels["images"])
            + len(validation_labels["images"])
        )

        if (total + 1) % VALIDATION_EVERY == 0:
            split, data = "validation", validation_labels
        else:
            split, data = "train", train_labels

        add_example(data, split, frame, object_name, category_id, box)

        # Save after every photo
        save_labels("train", train_labels)
        save_labels("validation", validation_labels)

        saved += 1

        print(f"Saved sample: {saved} -> {split}")

    elif key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

print(f"\nCollection completed: {saved} samples")
