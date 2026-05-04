#!/usr/bin/env python3
"""Run real-time traffic sign detection from the laptop camera.

Examples:
  python webcam_detect.py
  python webcam_detect.py --camera 0 --conf 0.35
    python webcam_detect.py --weights runs/detect/runs/detect/391-project/weights/best.pt --device cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


WINDOW_NAME = "YOLO Traffic Sign Detection"
PREFERRED_WEIGHTS = Path("runs/detect/runs/detect/391-project-track-data-2/weights/best.pt")


def find_latest_best_weights(base_dir: Path) -> Path:
    preferred_path = base_dir / PREFERRED_WEIGHTS
    if preferred_path.exists():
        return preferred_path

    candidates = list(base_dir.glob("runs/detect/**/weights/best.pt"))
    if not candidates:
        raise FileNotFoundError(
            "Could not find any best.pt under runs/detect. Train first or pass --weights."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time webcam inference with a trained YOLO model.")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights (.pt). Defaults to newest runs/detect/**/weights/best.pt.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index to open.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", type=str, default=None, help="Device like cpu, mps, 0, 0,1.")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument(
        "--hide-fps",
        action="store_true",
        help="Disable the FPS overlay in the preview window.",
    )
    return parser.parse_args()


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. Try --camera 1 or allow camera access."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_fps(frame, fps: float) -> None:
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    weights_path = Path(args.weights) if args.weights else find_latest_best_weights(repo_root)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    print(f"Using weights: {weights_path}")
    print("Press 'q' in the video window to quit.")

    model = YOLO(str(weights_path))
    cap = open_camera(args.camera, args.width, args.height)

    previous_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read a frame from the camera.")

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )
            annotated_frame = results[0].plot()

            current_time = time.perf_counter()
            fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            if not args.hide_fps:
                draw_fps(annotated_frame, fps)

            cv2.imshow(WINDOW_NAME, annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
