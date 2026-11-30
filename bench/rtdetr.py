"""Run the pinned ISWDS RT-DETR v2 export, then decode the verified numeric IDs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from yolo11m import DEMO, engine, ensure_weights


MODEL = "ISWDS_RT-DETR_v2_model.onnx"
SHA = "1afdfd5b1f39dcd9f927b3ac25662487d3ac2e7fe823d7322b1065a7e887bb3b"
URL = engine.YOLO_URL.rsplit("/", 1)[0] + "/" + MODEL
# Crosswalk verified against the authors' labelled examples and confusion matrix.
# https://www.mdpi.com/2076-3417/15/20/11096 (figures 3, 4 and 8)
LABELS = (
    "roots",
    "surface_damage",
    "seal_intrusion",
    "displaced_joint",
    "structural_damage",
    "settled_deposits",
    "infiltration",
    "attached_deposits",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEMO)
    parser.add_argument("--model", type=Path, default=engine.MODEL_DIR / MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ensure_weights(args.model, sha=SHA, url=URL)
    numeric = args.out / "rtdetr_numeric.csv"
    metadata = numeric.with_suffix(".json")
    state = json.loads(metadata.read_text("utf8")) if metadata.is_file() else {}
    demo = engine.is_lateral3(args.video)
    video_sha = engine.digest(args.video)
    use_cache = (
        numeric.is_file()
        and state.get("video_sha256") == video_sha
        and state.get("model_sha256") == SHA
        and state.get("masked_demo") == demo
        and state.get("csv_sha256") == engine.digest(numeric)
    )
    if not use_cache:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("rtdetr_numeric.py")),
                "--video",
                str(args.video),
                "--out",
                str(args.out),
                "--model",
                str(args.model),
            ],
            check=True,
        )
    target = args.out / "rtdetr.csv"
    temp = target.with_suffix(".csv.tmp")
    with (
        numeric.open(encoding="utf-8", newline="") as src,
        temp.open("w", encoding="utf-8", newline="") as out,
    ):
        rows = csv.DictReader(src)
        writer = csv.writer(out)
        writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
        for row in rows:
            label = int(row["numeric_label"])
            if not 0 <= label < len(LABELS):
                raise ValueError(f"Unknown RT-DETR label: {label}")
            writer.writerow(
                [
                    row["time_s"],
                    LABELS[label],
                    row["score"],
                    row["x1"],
                    row["y1"],
                    row["x2"],
                    row["y2"],
                ]
            )
    temp.replace(target)
    print(f"RT-DETR scores: {target}")


if __name__ == "__main__":
    main()
