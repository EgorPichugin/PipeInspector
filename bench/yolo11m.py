"""Run the ISWDS YOLO11m model locally, saving the best box per frame and class."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import engine

MODEL = "ISWDS_yolov11m_12b_50e.onnx"
SHA = "e1802ba26d31d905066dbc009f12afc3e1c0f35d0c6ac047e7ce8fb2043ea498"
URL = engine.YOLO_URL.rsplit("/", 1)[0] + "/" + MODEL
DEMO = PROJECT / "demo" / "lateral3" / "video.mp4"
LABELS = [
    "roots",
    "surface_damage",
    "seal",
    "displaced_joint",
    "structural_damage",
    "hardened_deposits",
    "infiltration",
    "grease",
]


def ensure_weights(path, sha=SHA, url=URL):
    if path.exists():
        if engine.digest(path) != sha:
            raise ValueError(f"Unexpected checksum: {path}")
        return
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dest:
        partial = Path(dest.name)
    try:
        with requests.get(url, stream=True, timeout=(20, 150)) as response:
            response.raise_for_status()
            with partial.open("wb") as dest:
                shutil.copyfileobj(response.raw, dest)
        if engine.digest(partial) != sha:
            raise ValueError("Downloaded ONNX checksum does not match the publisher")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def main():
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=DEMO)
    p.add_argument("--model", type=Path, default=engine.MODEL_DIR / MODEL)
    p.add_argument(
        "--out", type=Path, required=True, help="Directory for scores and timing"
    )
    args = p.parse_args()
    video = args.video.resolve()
    masks = engine.overlay_masks(video)
    ensure_weights(args.model)
    start = perf_counter()
    cv2.setNumThreads(min(4, os.cpu_count() or 1))
    net = cv2.dnn.readNetFromONNX(str(args.model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "yolo11m.csv"
    partial = target.with_suffix(".csv.tmp")
    samples = 0
    try:
        with partial.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
            for _, sec, frame, _ in engine.sample_frames(video):
                blob, transform = engine.yolo_tensor(engine.masked(frame, masks))
                net.setInput(blob)
                output = net.forward()
                if output.shape[:2] != (1, 12) or output.ndim != 3:
                    raise ValueError(f"Unexpected detector output shape {output.shape}")
                for i, label in enumerate(LABELS):
                    hit = engine.best_box(output[0].T, i, transform, 0.05)
                    if hit:
                        score, box = hit
                        w.writerow([sec, label, score, *box])
                samples += 1
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    timing = dict(
        model=MODEL,
        sha256=SHA,
        video_sha256=engine.digest(video),
        backend="OpenCV CPU",
        version=cv2.__version__,
        elapsed_s=round(perf_counter() - start, 2),
        samples=samples,
        sample_fps=2,
        score_floor=0.05,
        masks=masks,
    )
    target.with_suffix(".json").write_text(
        json.dumps(timing, indent=2), encoding="utf-8"
    )
    print(timing)


if __name__ == "__main__":
    main()
