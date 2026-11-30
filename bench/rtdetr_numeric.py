"""Export RT-DETR's numeric predictions independently of the optional label crosswalk."""

import csv
import json
from pathlib import Path
import sys
from time import perf_counter
import argparse
import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import onnxruntime as ort
from engine import sample_frames, masked, digest, MODEL_DIR, overlay_masks

DEMO = PROJECT / "demo/lateral3/video.mp4"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=DEMO)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--model", type=Path, default=MODEL_DIR / "ISWDS_RT-DETR_v2_model.onnx"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    start = perf_counter()
    session = ort.InferenceSession(
        str(a.model), options, providers=["CPUExecutionProvider"]
    )
    overlays = overlay_masks(a.video)
    temp = a.out / "rtdetr_numeric.partial"
    count = 0
    with temp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "numeric_label", "score", "x1", "y1", "x2", "y2"])
        for _, t, frame, _ in sample_frames(a.video):
            tensor = cv2.dnn.blobFromImage(
                masked(frame, overlays), 1.0 / 255, (640, 640), swapRB=True
            )
            ids, boxes, scores = session.run(
                ["labels", "boxes", "scores"],
                {
                    "images": tensor,
                    "orig_target_sizes": np.array([[640, 640]], np.int64),
                },
            )
            used = set()
            for i in np.argsort(-scores[0]):
                c = int(ids[0, i])
                if c in used:
                    continue
                box = np.clip(boxes[0, i] / 640, 0, 1)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                w.writerow([t, c, float(scores[0, i]), *box])
                used.add(c)
            count += 1
    temp.replace(a.out / "rtdetr_numeric.csv")
    (a.out / "rtdetr_numeric.json").write_text(
        json.dumps(
            dict(
                samples=count,
                elapsed_s=round(perf_counter() - start, 1),
                model_sha256=digest(a.model),
                video_sha256=digest(a.video),
                backend="ONNX Runtime CPU",
                masked_demo=bool(overlays),
                csv_sha256=digest(a.out / "rtdetr_numeric.csv"),
                input="RGB 640-square warp, [0,1]",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
