"""Prepare and evaluate a CCTV inspection with the upstream SewerMan inference module."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import masked, sample_frames, overlay_masks

DEMO = ROOT / "demo" / "lateral3" / "video.mp4"
CLASS_NAMES = {
    "RO": "roots",
    "RB": "structural_damage",
    "FS": "displaced_joint",
    "AF": "settled_deposits",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Upstream directory containing inference.py",
    )
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="SewerNet_Sewer_ML.ckpt"
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable with upstream dependencies",
    )
    parser.add_argument("--video", type=Path, default=DEMO)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    for required in (
        source / "inference.py",
        args.checkpoint,
        source / "model_data/ViT-B-32.pt",
        source / "model_data/resnet50_stl_material.pth",
    ):
        if not required.is_file():
            parser.error(f"Missing {required}")
    import cv2

    video = args.video.resolve()
    masks = overlay_masks(video)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        times = {}
        with (folder / "SewerML_Test.csv").open(
            "w", newline="", encoding="utf-8"
        ) as out:
            writer = csv.writer(out)
            writer.writerow(["Filename"])
            for idx, seconds, image, _ in sample_frames(video):
                name = f"{idx:08d}.png"
                ok, png = cv2.imencode(".png", masked(image, masks))
                if not ok:
                    raise OSError(f"Could not encode {name}")
                (folder / name).write_bytes(png.tobytes())
                times[name] = seconds
                writer.writerow([name])

        # Upstream's CLI calls parse_args(args=[]); use its public function instead.
        call = (
            "import sys; from inference import run_inference; "
            "run_inference(dict(ann_root=sys.argv[1], data_root=sys.argv[1], "
            "results_output=sys.argv[1], model_path=sys.argv[2], model_version='sewerman', "
            "split='Test', best_weights=True, batch_size=2, workers=0))"
        )
        subprocess.run(
            [args.python, "-c", call, str(folder), str(args.checkpoint.resolve())],
            cwd=source,
            check=True,
        )
        scores = folder / "sewerman_test_sigmoid.csv"
        with scores.open(encoding="utf-8-sig", newline="") as inp:
            rows = list(csv.DictReader(inp))
        if len(rows) != len(times) or {r["Filename"] for r in rows} != times.keys():
            raise ValueError(
                "SewerMan returned an incomplete or mismatched frame sequence"
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
            for row in rows:
                for code, name in CLASS_NAMES.items():
                    writer.writerow(
                        [times[row["Filename"]], name, float(row[code]), "", "", "", ""]
                    )


if __name__ == "__main__":
    main()
