"""Run the ISWDS detector on four overlapping windows and report frame-normalized boxes."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2

from baseline import DEMO, YOLO, engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEMO)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    video = args.video.resolve()
    masks = engine.overlay_masks(video)
    args.out.mkdir(parents=True, exist_ok=True)
    engine.download_models(only=engine.YOLO_FILE)
    start = perf_counter()
    cv2.setNumThreads(4)
    model = engine.load_yolo()
    dst = args.out / "yolo11s_tiles.csv"
    tmp = dst.with_suffix(".csv.tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
        for _, sec, frame, _ in engine.sample_frames(video):
            img = engine.masked(frame, masks)
            height, width = img.shape[:2]
            ch, cw = max(1, round(0.65 * height)), max(1, round(0.65 * width))
            best = {}
            for top in (0, height - ch):
                for left in (0, width - cw):
                    tensor, transform = engine.yolo_tensor(
                        img[top : top + ch, left : left + cw]
                    )
                    out = model(tensor)
                    if out.shape[:2] != (1, 12):
                        raise ValueError(f"Unexpected ISWDS output shape {out.shape}")
                    candidates = out[0].T
                    for class_id, kind in YOLO.items():
                        hit = engine.best_box(candidates, class_id, transform, 0.0)
                        if hit and (kind not in best or hit[0] > best[kind][0]):
                            score, (x1, y1, x2, y2) = hit
                            best[kind] = (
                                score,
                                (left + cw * x1) / width,
                                (top + ch * y1) / height,
                                (left + cw * x2) / width,
                                (top + ch * y2) / height,
                            )
            writer.writerows([sec, kind, *values] for kind, values in best.items())
            count += 1
            if count % 30 == 0:
                print(f"Completed {count} frames", flush=True)
    tmp.replace(dst)
    print(
        f"yolo11s_tiles: {count} samples in {perf_counter() - start:.1f} s", flush=True
    )


if __name__ == "__main__":
    main()
