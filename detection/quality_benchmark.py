
import cv2
import torch
from collections import defaultdict
from ultralytics import YOLO

VIDEO = "balkumari.mp4"
MODEL = "yolo11s.pt"

IMAGE_SIZES = [640, 960, 1280]
CLASSES = [2, 3, 5, 7]

SAMPLE_FRAMES = 100
WARMUP_FRAMES = 5

CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


def compare_detections(model, image_size):
    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO}")

    totals = defaultdict(int)
    confidence_totals = defaultdict(float)
    timings = []

    frame_no = 0
    sampled = 0

    print(f"\nTesting image size: {image_size}")

    while sampled < SAMPLE_FRAMES:
        ok, frame = cap.read()

        if not ok:
            break

        frame_no += 1

        # Use the same every-other-frame sampling.
        if frame_no % 2 == 0:
            continue

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        import time
        start = time.perf_counter()

        result = model.predict(
            source=frame,
            imgsz=image_size,
            conf=0.1,
            iou=0.6,
            classes=CLASSES,
            device=0,
            verbose=False
        )[0]

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        if sampled >= WARMUP_FRAMES:
            timings.append(elapsed)

            if result.boxes is not None:
                for cls, conf in zip(
                    result.boxes.cls.int().tolist(),
                    result.boxes.conf.tolist()
                ):
                    totals[cls] += 1
                    confidence_totals[cls] += conf

        sampled += 1

    cap.release()

    print(f"Frames evaluated: {len(timings)}")

    for cls in CLASSES:
        total = totals[cls]
        avg_conf = (
            confidence_totals[cls] / total
            if total else 0
        )

        print(
            f"{CLASS_NAMES[cls]}: "
            f"{total} detections | "
            f"Average confidence: {avg_conf:.3f}"
        )

    if timings:
        avg_ms = sum(timings) / len(timings) * 1000
        print(f"Average inference time: {avg_ms:.2f} ms/frame")

    return totals


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))

    model = YOLO(MODEL)

    for size in IMAGE_SIZES:
        compare_detections(model, size)

    print("\nQuality comparison completed.")


if __name__ == "__main__":
    main()
