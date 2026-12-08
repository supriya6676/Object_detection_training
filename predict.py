
import cv2
import os

from ultralytics import YOLO


# ----------------------------------
# 1. Load trained model
# ----------------------------------

MODEL_PATH = "models/object_model.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"{MODEL_PATH} not found! Run train_data.py first"
    )

model = YOLO(MODEL_PATH)

CONFIDENCE = 0.5   # hide boxes below 50% confidence


# ----------------------------------
# 2. Open webcam
# ----------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")


# ----------------------------------
# 3. Real-time detection
# ----------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    # Mirror webcam (same as collect_data.py)
    frame = cv2.flip(frame, 1)

    # Detect objects (YOLO works directly on the OpenCV BGR frame)
    result = model(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )[0]

    # ----------------------------------
    # 4. Draw detections
    # ----------------------------------

    for box in result.boxes:

        # Top-left and bottom-right corners, in pixels
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        object_name = model.names[int(box.cls[0])]
        confidence = float(box.conf[0]) * 100

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            f"{object_name}: {confidence:.2f}%",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    # ----------------------------------
    # 5. Display information
    # ----------------------------------

    cv2.putText(
        frame,
        f"Objects: {len(result.boxes)}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Real-Time Object Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ----------------------------------
# 6. Release resources
# ----------------------------------

cap.release()

cv2.destroyAllWindows()

print("Object detection stopped.")
