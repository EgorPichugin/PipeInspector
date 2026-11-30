"""Score all native labels on sampled frames using the installed baseline weights."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import engine

DEMO = PROJECT / "demo" / "lateral3" / "video.mp4"
SEWER_LABELS = "RB OB PF DE FS IS RO IN AF BE FO GR PH PB OS OP OK".split()
RESNET = dict(enumerate(SEWER_LABELS)) | engine.RESNET_CLASSES
YOLO = dict(
    enumerate(
        [
            "roots",
            "surface_damage",
            "seal",
            "displaced_joint",
            "structural_damage",
            "hardened_deposits",
            "infiltration",
            "grease",
        ]
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEMO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("both", "resnet", "yolo11s"), default="both"
    )
    args = parser.parse_args()
    video = args.video.resolve()
    masks = engine.overlay_masks(video)
    args.out.mkdir(parents=True, exist_ok=True)
    engine.download_models(
        only={"resnet": engine.RESNET_FILE, "yolo11s": engine.YOLO_FILE}.get(args.model)
    )
    for name, labels, run in (
        ("resnet", RESNET, engine.run_resnet),
        ("yolo11s", YOLO, engine.run_yolo),
    ):
        if args.model not in ("both", name):
            continue
        start = perf_counter()
        hits = run(video, masks, 0.0, lambda *a: None, labels)
        elapsed = perf_counter() - start
        dest = args.out / (name + ".csv")
        temp = dest.with_suffix(".csv.tmp")
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
            for hit in hits:
                writer.writerow(
                    [hit.time_s, hit.defect, hit.score, *(hit.box or [""] * 4)]
                )
        temp.replace(dest)
        print(
            f"{name}: {len(hits)} rows / {len({h.time_s for h in hits})} samples in {elapsed:.2f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
