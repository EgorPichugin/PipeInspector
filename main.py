"""Run the local pipe inspection test with python main.py [video.mp4]."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

from engine import DEMO_VIDEO, LATERAL3_SOURCE_URL, analyze, is_lateral3, overlay_masks, sample_frames
from inspection_report import populate_distances, write_inspection_report

ROOT = Path(__file__).resolve().parent
DEMO = DEMO_VIDEO
RESULTS = ROOT / "results"
TYPES = ("displaced_joint", "roots", "structural_damage", "hardened_deposits")
COLUMNS = [
    "time_s",
    "start_s",
    "end_s",
    "type",
    "resnet_score",
    "yolo_score",
    "priority",
    "original_jpeg",
    "box_xyxy_normalized",
    "id",
    "source",
    "resnet_time_s",
    "yolo_time_s",
    "distance_m",
    "distance_source",
    "source_model",
    "score",
]


def model_row(event):
    row = {key: event.get(key) for key in COLUMNS}
    if "model" in event:
        row["source_model"] = event["model"]
    else:
        # The legacy pipeline uses the YOLO peak for the photo when a box exists.
        source = "yolo" if event["box"] else "resnet"
        row["source_model"] = "yolo11s" if source == "yolo" else source
        row["score"] = event[source + "_score"]
    row.update(
        source="model",
        priority="high" if event["high_priority"] else "review",
        original_jpeg="frames/" + event["frame"],
        box_xyxy_normalized=event["box"],
    )
    return row


def profile_events(video, out, config):
    from bench.compare import (
        get_events,
        merge_proposals,
        read,
        root_specialist,
        deposit_specialist,
    )
    import cv2

    scores = {}
    score_dir = out / "scores"
    score_dir.mkdir(parents=True)
    for model in config["models"]:
        if model in ("resnet", "yolo11s"):
            script, extra = "baseline.py", ["--model", model]
        elif model in (
            "resnet_tiles",
            "resnet_luminance",
            "yolo11s_tiles",
            "yolo11m",
            "rtdetr",
        ):
            script, extra = model + ".py", []
        else:
            raise ValueError(f"Unsupported model in recommended.json: {model}")
        print(f"Running {model} on {video.name}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench" / script),
                "--video",
                str(video),
                "--out",
                str(score_dir),
                *extra,
            ],
            check=True,
        )
        scores[model] = read(score_dir / (model + ".csv"))
    thresholds = dict.fromkeys(scores, float(config["threshold"]))
    if config["fusion"] == "merged_peaks":
        events = merge_proposals(
            [get_events(scores, {m: t}) for m, t in thresholds.items()]
        )
    elif config["fusion"] == "deposit_specialist":
        events = deposit_specialist(scores, thresholds)
    elif config["fusion"] == "root_specialist":
        events = root_specialist(scores, thresholds)
    elif config["fusion"] == "pooled_frames":
        events = get_events(scores, thresholds)
    else:
        raise ValueError(f"Unknown fusion: {config['fusion']}")
    frames = out / "frames"
    frames.mkdir()
    by_time = defaultdict(list)
    for event in events:
        by_time[event["time_s"]].append(frames / event["frame"])
    if by_time:
        for _, t, image, _ in sample_frames(video):
            paths = by_time.pop(t, [])
            if paths:
                ok, encoded = cv2.imencode(
                    ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                if not ok:
                    raise OSError("Could not encode original frame")
                for path in paths:
                    path.write_bytes(encoded.tobytes())
            if not by_time:
                break
        if by_time:
            raise ValueError("Original frames are missing for some model observations.")
    return events


def inspect(
    video,
    baseline=False,
    profile_path=ROOT / "recommended.json",
    *,
    compare_reference=True,
    results_dir=RESULTS,
):
    out = results_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Input: {video}", flush=True)

    def progress(percent, stage):
        print(f"{percent:3}%  {stage}", flush=True)

    if baseline:
        events = analyze(video, out, progress, overlay_masks(video), multiclass=True)
        metadata = dict(method="ResNet-101 + YOLO11s", scope=list(TYPES))
    else:
        config = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        events = profile_events(video, out, config)
        models = config["models"]
        scope = list(TYPES[:3])
        if any(m.startswith(("resnet", "rtdetr")) for m in models):
            scope.append("settled_deposits")
        if "specialist" not in config["fusion"] and any(
            m.startswith("yolo") for m in models
        ):
            scope.append("hardened_deposits")
        labels = {
            "resnet_tiles": "ResNet-101 (tiles)",
            "yolo11s_tiles": "YOLO11s (tiles)",
            "rtdetr": "RT-DETR v2",
        }
        method = " + ".join(labels.get(model, model) for model in models)
        metadata = dict(
            method=f"{method} | threshold {config['threshold']}", scope=scope, **config
        )
    (out / "method.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = populate_distances(out, [model_row(e) for e in events])
    with (out / "findings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Report: {write_inspection_report(out, video, rows, method=metadata['method'], scope=metadata['scope'])}"
    )
    print(f"Candidates: {len(events)}")
    for kind in metadata["scope"]:
        print(f"  {kind}: {sum(event['type'] == kind for event in events)}")
    if (
        compare_reference
        and is_lateral3(video)
        and (DEMO.parent / "reference.csv").is_file()
    ):
        from reference import write_reference_check

        for message in write_reference_check(out, events):
            print(message)
    (out / "source_video.txt").write_text(str(video), encoding="utf-8")
    print(f"Output: {out}", flush=True)


def add_line_deviation(video, seconds, out, results_dir=RESULTS):
    import cv2

    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Enter a finite, non-negative timestamp in seconds.")
    if out is None:
        # Use the last completed run for this particular video.
        for source in sorted(results_dir.glob("*/source_video.txt"), reverse=True):
            if Path(source.read_text(encoding="utf-8")) == video:
                out = source.parent
                break
    if out is None or not (out / "source_video.txt").is_file():
        raise ValueError(
            "Run the video analysis first or select a completed run with --run."
        )
    recorded = Path((out / "source_video.txt").read_text(encoding="utf-8"))
    if recorded != video:
        raise ValueError(
            f"The selected run belongs to {recorded}. Pass that video as the input."
        )
    meta_file = out / "method.json"
    meta = (
        json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    )
    report_args = {key: meta[key] for key in ("method", "scope") if key in meta}

    # Select the nearest original sampled frame using the same video timestamps as inference.
    nearest = None
    for idx, stamp, frame, duration in sample_frames(video):
        if nearest is None or abs(stamp - seconds) < abs(nearest[1] - seconds):
            nearest = (idx, stamp, frame)
        if stamp >= seconds:
            break
    if nearest is None or (
        stamp < seconds and (seconds >= duration or seconds - stamp >= 0.5)
    ):
        raise ValueError("The timestamp is outside the sampled video.")
    idx, stamp, frame = nearest
    event_id = f"manual_line_deviation_{idx}"
    jpeg = f"frames/{event_id}.jpg"
    findings = out / "findings.csv"
    with findings.open("r+", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields not in (COLUMNS, COLUMNS[:-2], COLUMNS[:-4]):
            raise ValueError("This run has an incompatible findings.csv format.")
        rows = list(reader)
        if any(row["id"] == event_id for row in rows):
            write_inspection_report(out, video, rows, **report_args)
            print(f"Already marked at {stamp:g}s in {findings}")
            return
        ok, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise OSError("Failed to encode the original frame.")
        (out / jpeg).write_bytes(image.tobytes())
        stream.seek(0, 2)
        manual = dict(
            time_s=stamp,
            start_s=stamp,
            end_s=stamp,
            type="line_deviation",
            priority="manual",
            original_jpeg=jpeg,
            id=event_id,
            source="manual",
        )
        populate_distances(out, [manual])
        csv.DictWriter(stream, fields, extrasaction="ignore").writerow(manual)
    if fields != COLUMNS:
        populate_distances(out, rows)
    write_inspection_report(out, video, [*rows, manual], **report_args)
    print(f"Saved manual line_deviation at {stamp:g}s in {findings}")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect an MP4 locally and create an illustrated PDF report."
    )
    parser.add_argument(
        "video", nargs="?", type=Path, default=DEMO,
        help="Input MP4 (default: demo/lateral3/video.mp4, the Drainify survey).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--baseline",
        action="store_true",
        help="Run the earlier ResNet + YOLO11s pipeline.",
    )
    mode.add_argument(
        "--mark-line-deviation",
        type=float,
        metavar="SECONDS",
        help="Add a manual line deviation to a completed run without running inference.",
    )
    parser.add_argument(
        "--run", type=Path, help="Folder to edit (default: latest run for this video)."
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Skip comparison with the engineer report.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="Parent directory for timestamped inspection runs (default: results/).",
    )
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        if video == DEMO:
            parser.error(
                "To run the Lateral 3 example, download the original survey from\n"
                f"{LATERAL3_SOURCE_URL}\nand save it as {DEMO}.\n"
                "To inspect a different recording, pass its MP4 path."
            )
        parser.error(f"Video file does not exist: {video}")
    if args.mark_line_deviation is None:
        if args.run is not None:
            parser.error("--run is only used with --mark-line-deviation.")
        inspect(
            video,
            args.baseline,
            compare_reference=not args.no_reference,
            results_dir=args.output_dir.resolve(),
        )
    else:
        try:
            add_line_deviation(
                video,
                args.mark_line_deviation,
                args.run,
                results_dir=args.output_dir.resolve(),
            )
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    main()
