
import time

import cv2
import torch
from ultralytics import YOLO

VIDEO = "balkumari.mp4"
MODEL = "yolo11s.pt"

IMAGE_SIZES = [640, 960, 1280]

# Test the same number of sampled frames for every image size.
WARMUP_FRAMES = 5
TEST_FRAMES = 200

# COCO class IDs: car, motorcycle, bus, truck
CLASSES = [2, 3, 5, 7]


def benchmark_size(model, image_size):
    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    processed = 0
    measured_frames = 0
    total_time = 0.0

    torch.cuda.reset_peak_memory_stats()

    print(f"\nTesting image size: {image_size}")

    try:
        while measured_frames < TEST_FRAMES:
            ok, frame = cap.read()

            if not ok:
                break

            processed += 1

            # Match the every-other-frame sampling in detect.py.
            if processed % 2 == 0:
                continue

            # Synchronize so GPU execution is included in timing.
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start = time.perf_counter()

            model.predict(
                source=frame,
                imgsz=image_size,
                conf=0.1,
                iou=0.6,
                classes=CLASSES,
                device=0,
                verbose=False
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            # Exclude initial warm-up frames from measurements.
            if measured_frames >= WARMUP_FRAMES:
                total_time += elapsed

            measured_frames += 1

    except torch.cuda.OutOfMemoryError:
        print(f"GPU ran out of memory at image size {image_size}.")
        print("Try a smaller image size.")
        torch.cuda.empty_cache()
        cap.release()
        return

    finally:
        cap.release()

    actual_test_frames = max(0, measured_frames - WARMUP_FRAMES)

    if actual_test_frames == 0:
        print("Not enough frames to complete the benchmark.")
        return

    average_time = total_time / actual_test_frames
    inference_fps = 1 / average_time

    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(f"Frames tested: {actual_test_frames}")
    print(f"Average processing time: {average_time * 1000:.2f} ms/frame")
    print(f"Average inference FPS: {inference_fps:.2f}")
    print(f"Peak GPU memory allocated: {peak_memory:.2f} MB")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check your PyTorch setup.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading YOLO model...")

    model = YOLO(MODEL)

    for image_size in IMAGE_SIZES:
        benchmark_size(model, image_size)

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
