"""Compare cached inference scores with the Lateral 3 reference. No model uses this reference."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from engine import digest, is_lateral3, sample_frames
from reference import REFERENCE, _span_coverage

MODELS = (
    "resnet",
    "yolo11s",
    "resnet_tiles",
    "yolo11s_tiles",
    "resnet_luminance",
    "yolo11m",
    "rtdetr",
    "sewerman",
)
POINTS = ("displaced_joint", "roots", "structural_damage")
DEPOSITS = ("hardened_deposits", "settled_deposits")
DEMO = PROJECT / "demo/lateral3/video.mp4"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def get_events(scores, thresholds):
    by_type = defaultdict(dict)
    for model, cutoff in thresholds.items():
        for row in scores[model]:
            kind = row["type"]
            if kind == "AF":
                kind = "settled_deposits"
            if kind not in POINTS + DEPOSITS:
                continue
            score = float(row["score"])
            if score < cutoff:
                continue
            sec = float(row["time_s"])
            saved = by_type[kind].get(sec)
            if saved is None or score > saved[0]:
                box = (
                    [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
                    if row["x1"]
                    else None
                )
                by_type[kind][sec] = (score, model, box)
    events = []
    for kind, by_time in by_type.items():
        group = []
        for t in sorted(by_time):
            if group and t - group[-1] > 1.50001:
                events.append(event(kind, group, by_time))
                group = []
            group.append(t)
        if group:
            events.append(event(kind, group, by_time))
    events.sort(key=lambda e: (e["start_s"], e["type"]))
    for i, e in enumerate(events, 1):
        e["id"] = f"event_{i:04d}"
        e["frame"] = e["id"] + ".jpg"
    return events


def event(kind, times, by_time):
    peak = max(times, key=lambda t: by_time[t][0])
    score, model, box = by_time[peak]
    return dict(
        type=kind,
        time_s=peak,
        start_s=times[0],
        end_s=times[-1],
        score=score,
        model=model,
        box=box,
        high_priority=score >= 0.7,
    )


def merge_proposals(groups):
    """Cross-model alternative: keep the strongest same-type peak within 1.5 seconds."""
    pooled = sorted((e for group in groups for e in group), key=lambda e: -e["score"])
    retained = []
    for e in pooled:
        if any(
            old["type"] == e["type"] and abs(old["time_s"] - e["time_s"]) <= 1.5
            for old in retained
        ):
            continue
        retained.append(dict(e))
    retained.sort(key=lambda e: (e["time_s"], e["type"]))
    for i, e in enumerate(retained, 1):
        e["id"] = f"event_{i:04d}"
        e["frame"] = e["id"] + ".jpg"
    return retained


def root_specialist(scores, thresholds):
    """Keep the base survey and add root proposals from the second model."""
    base = get_events(scores, {"resnet_tiles": thresholds["resnet_tiles"]})
    specialist = next(m for m in thresholds if m != "resnet_tiles")
    additional = get_events(scores, {specialist: thresholds[specialist]})
    return merge_proposals([base, [e for e in additional if e["type"] == "roots"]])


def deposit_specialist(scores, thresholds):
    # Fuse only the sediment scores from RT-DETR and ResNet. Keep the independent
    # root detector's rare proposals and the ResNet joint/damage peaks intact.
    t = thresholds["resnet_tiles"]
    base = root_specialist(
        scores, {"resnet_tiles": t, "yolo11s_tiles": thresholds["yolo11s_tiles"]}
    )
    sediment = get_events(scores, {"resnet_tiles": t, "rtdetr": thresholds["rtdetr"]})
    return merge_proposals(
        [
            [e for e in base if e["type"] != "settled_deposits"],
            [e for e in sediment if e["type"] == "settled_deposits"],
        ]
    )


def evaluate(events, refs):
    counts = dict.fromkeys(POINTS, 0)
    details = []
    matched = set()
    for ref in refs:
        if ref["kind"] != "point":
            continue
        t = float(ref["start_s"])
        nearby = [
            e
            for e in events
            if e["type"] == ref["type"]
            and e["id"] not in matched
            and abs(e["time_s"] - t) <= 3
        ]
        best = min(nearby, key=lambda e: abs(e["time_s"] - t), default=None)
        if best:
            matched.add(best["id"])
            counts[ref["type"]] += 1
        details.append(
            dict(
                type=ref["type"],
                metres=ref["start_m"],
                code=ref["code"],
                reference_s=t,
                candidate_s=best["time_s"] if best else "",
                event_id=best["id"] if best else "",
                evidence="frames/" + best["frame"] if best else "",
            )
        )
    interval = next(r for r in refs if r["kind"] == "interval")
    start, end = float(interval["start_s"]), float(interval["end_s"])
    stats = dict(
        counts,
        matched_points=len(matched),
        point_candidates=sum(e["type"] in POINTS for e in events),
    )
    for kind in DEPOSITS:
        stats[kind + "_span_pct"] = round(
            100
            * _span_coverage([e for e in events if e["type"] == kind], start, end)
            / (end - start),
            1,
        )
    return dict(stats, total_candidates=len(events)), details


def export(out, video, events, method):
    from inspection_report import write_inspection_report
    import cv2

    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    by_time = defaultdict(list)
    for e in events:
        by_time[e["time_s"]].append(e["frame"])
    for _, t, frame, _ in sample_frames(video):
        for name in by_time.pop(t, []):
            if not cv2.imwrite(str(frames / name), frame):
                raise OSError(name)
    if by_time:
        raise ValueError("Prediction timestamps do not match this video")
    scope = list(POINTS)
    if any(m in method for m in ("resnet", "sewerman", "rtdetr")):
        scope.append("settled_deposits")
    if "yolo" in method and "specialist" not in method:
        scope.append("hardened_deposits")
    write_inspection_report(out, video, events, method=method, scope=scope)
    if events:
        write(
            out / "findings.csv",
            [
                dict(
                    id=e["id"],
                    type=e["type"],
                    start_s=e["start_s"],
                    end_s=e["end_s"],
                    time_s=e["time_s"],
                    source_model=e["model"],
                    score=e["score"],
                    priority="high" if e["high_priority"] else "review",
                    box_xyxy_normalized=json.dumps(e["box"]),
                    original_jpeg="frames/" + e["frame"],
                    distance_m=e.get("distance_m", ""),
                )
                for e in events
            ],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("--video", type=Path, default=DEMO, help="Lateral 3 MP4 used for these scores.")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if not args.video.is_file() or not is_lateral3(args.video):
        p.error("The engineer reference applies only to a recognized Lateral 3 MP4. Supply it with --video.")
    metadata = args.scores / "rtdetr_numeric.json"
    if metadata.exists() and json.loads(metadata.read_text("utf-8"))["video_sha256"] != digest(args.video):
        p.error("The RT-DETR scores were computed on another video. Supply the exact input MP4.")
    scores = {
        m: read(args.scores / (m + ".csv"))
        for m in MODELS
        if (args.scores / (m + ".csv")).is_file()
    }
    if not scores:
        p.error("No model score files found")
    groups = [(m,) for m in scores]
    for g in [
        ("resnet", "yolo11s"),
        ("resnet", "resnet_tiles", "yolo11s"),
        ("resnet", "yolo11m"),
        ("resnet", "rtdetr"),
        ("resnet_tiles", "yolo11m"),
        ("resnet_tiles", "rtdetr"),
        ("resnet_tiles", "yolo11s_tiles"),
        ("resnet_tiles", "resnet_luminance"),
        ("resnet_tiles", "yolo11s_tiles", "rtdetr"),
        tuple(scores),
    ]:
        if all(m in scores for m in g) and not any(
            set(g) == set(old) for old in groups
        ):
            groups.append(g)
    refs = read(REFERENCE)
    trials = []
    for group in groups:
        for cutoff in (0.05, 0.10, 0.25):
            thresholds = dict.fromkeys(group, cutoff)
            events = get_events(scores, thresholds)
            options = {"pooled_frames": events}
            if len(group) > 1:
                options["merged_peaks"] = merge_proposals(
                    [get_events(scores, {m: cutoff}) for m in group]
                )
            if len(group) == 2 and "resnet_tiles" in group:
                options["root_specialist"] = root_specialist(scores, thresholds)
            if group == ("resnet_tiles", "yolo11s_tiles", "rtdetr"):
                options["deposit_specialist"] = deposit_specialist(scores, thresholds)
            for fusion, proposals in options.items():
                stats, details = evaluate(proposals, refs)
                trials.append(
                    (
                        dict(
                            models="+".join(group),
                            fusion=fusion,
                            threshold=cutoff,
                            **stats,
                        ),
                        details,
                        proposals,
                    )
                )
    # Prefer point recall, then critical root and fracture matches. Within a 10% review
    # budget above the fewest tied proposals, prefer greater settled-deposit span.
    best_count = max(t[0]["matched_points"] for t in trials)
    point_leaders = [t for t in trials if t[0]["matched_points"] == best_count]

    def severity(trial):
        return (
            int(any(r["code"] == "RMJ" and r["event_id"] for r in trial[1])),
            trial[0]["roots"] + trial[0]["structural_damage"],
        )

    best_severity = max(severity(t) for t in point_leaders)
    fewest = min(
        t[0]["total_candidates"] for t in point_leaders if severity(t) == best_severity
    )
    review_limit = fewest + max(1, round(fewest * 0.10))

    def ranking(trial):
        row = trial[0]
        return (
            -row["matched_points"],
            tuple(-x for x in severity(trial)),
            row["total_candidates"] > review_limit,
            -row["settled_deposits_span_pct"],
            row["total_candidates"],
            len(row["models"].split("+")),
        )

    trials.sort(key=ranking)
    write(args.scores / "comparison.csv", [v[0] for v in trials])
    per_point = []
    for row, details, events in trials:
        for match in details:
            per_point.append(
                dict(
                    models=row["models"],
                    fusion=row["fusion"],
                    threshold=row["threshold"],
                    **{k: v for k, v in match.items() if k != "evidence"},
                )
            )
    write(args.scores / "all_point_matches.csv", per_point)
    summary, details, events = trials[0]
    print(json.dumps(summary, indent=2))
    if args.export:
        out = args.scores / "selected"
        out.mkdir(exist_ok=True)
        export(
            out,
            args.video,
            events,
            f"{summary['models']} | {summary['fusion']} | {summary['threshold']}",
        )
        write(out / "point_matches.csv", details)
        from reference import write_reference_check

        write_reference_check(out, events)
        from visual_audit import build_audit

        build_audit(out, args.video, details)


if __name__ == "__main__":
    main()
