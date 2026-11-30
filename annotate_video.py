"""Render frame-level RT-DETR detections and save their pixel coordinates."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from datetime import datetime

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "bench"))
from rtdetr import LABELS, MODEL, SHA, URL
from yolo11m import engine, ensure_weights
from rtdetr_numeric import ort

KINDS = {"displaced_joint", "roots", "structural_damage", "settled_deposits"}


def overlaps(a, b):
    """Require an intersection-over-union of at least 0.30."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection >= 0.30 * (area_a + area_b - intersection)


def draw_detections(frame, candidates, previous, threshold):
    current = {}
    for score, kind, box in sorted(candidates, key=lambda hit: hit[0], reverse=True):
        if kind in current:
            continue
        if score < threshold:
            if (
                score < 0.35
                or kind not in previous
                or not overlaps(box, previous[kind])
            ):
                continue
        current[kind] = box
        x1, y1, x2, y2 = box
        color = (55, 220, 70) if score > 0.7 else (0, 185, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"{kind.replace('_', ' ')} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        x = min(x1, max(0, frame.shape[1] - tw - 9))
        y = max(y1 - 3, th + 6)
        cv2.rectangle(frame, (x, y - th - 5), (x + tw + 8, y + base), color, -1)
        cv2.putText(
            frame,
            label,
            (x + 4, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (12, 12, 12),
            2,
            cv2.LINE_AA,
        )
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--display-threshold",
        type=float,
        default=0.469,
        help="Minimum score to draw (CSV retains scores >= 0.05)",
    )
    args = parser.parse_args()
    if not 0.05 <= args.display_threshold <= 1:
        parser.error("--display-threshold must be between 0.05 and 1")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {args.video}")
    w, h, fps, total = [cap.get(i) for i in (3, 4, 5, 7)]
    w, h, total = int(w), int(h), int(total)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    weights = engine.MODEL_DIR / MODEL
    ensure_weights(weights, sha=SHA, url=URL)
    session = ort.InferenceSession(
        str(weights), opts, providers=["CPUExecutionProvider"]
    )
    out = ROOT / "results" / datetime.now().strftime("frame_boxes_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    tmp = out / "frames.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Cannot encode video")
    previous = {}
    i = 0
    try:
        with (out / "boxes.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(
                ["frame_index", "time_s", "class", "score", "x1", "y1", "x2", "y2"]
            )
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                tensor = cv2.dnn.blobFromImage(frame, 1 / 255, (640, 640), swapRB=True)
                ids, boxes, scores = session.run(
                    ["labels", "boxes", "scores"],
                    {
                        "images": tensor,
                        "orig_target_sizes": np.array([[640, 640]], np.int64),
                    },
                )
                candidates = []
                for j in np.argsort(-scores[0]):
                    score = float(scores[0, j])
                    kind = LABELS[int(ids[0, j])]
                    if score < 0.05 or kind not in KINDS:
                        continue
                    coords = np.clip(boxes[0, j] / 640, 0, 1) * [
                        w - 1,
                        h - 1,
                        w - 1,
                        h - 1,
                    ]
                    x1, y1, x2, y2 = np.rint(coords).astype(int)
                    if x1 >= x2 or y1 >= y2:
                        continue
                    rows.writerow(
                        [i, round(i / fps, 4), kind, round(score, 6), x1, y1, x2, y2]
                    )
                    candidates.append((score, kind, (x1, y1, x2, y2)))
                previous = draw_detections(
                    frame, candidates, previous, args.display_threshold
                )
                writer.write(frame)
                i += 1
                if i % 150 == 0:
                    print(f"{i}/{total}", flush=True)
    finally:
        writer.release()
        cap.release()
    if i != total or i == 0:
        raise RuntimeError(f"Decoded {i} of {total} frames")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(tmp),
            "-i",
            str(args.video),
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out / "annotated.mp4"),
        ],
        check=True,
    )
    tmp.unlink()
    print(f"Saved {i} frames", flush=True)


if __name__ == "__main__":
    main()
