"""Compare demo model proposals with the engineer's records, independently of inference.

Report: https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf
Metres, codes and grades are from PDF pages 18–19. Times are the video frames
matching the report photographs on pages 21–23 (pipe interior, excluding
overlays, normalized grayscale correlation > 0.9997). The repeated RFJ at
0 m has the same photograph and is scored once at that location.
"""

import csv
from collections import defaultdict
from pathlib import Path


REFERENCE = Path(__file__).resolve().parent / "demo" / "lateral3" / "reference.csv"
TOLERANCE_S = 3.0


def _span_coverage(events, start, end):
    """Seconds covered by the union of clipped event spans; one-frame hits have zero span."""
    covered = 0.0
    last = start
    for event in sorted(events, key=lambda e: e["start_s"]):
        right = min(end, event["end_s"])
        covered += max(0.0, right - max(last, event["start_s"]))
        last = max(last, right)
    return covered


def write_reference_check(out, events):
    """Write a per-location demo comparison, returning printable summary lines."""
    with REFERENCE.open(newline="", encoding="utf-8") as source:
        references = list(csv.DictReader(source))

    counts = defaultdict(lambda: [0, 0])
    comparison = []
    summary = []
    used = set()
    for ref in references:
        label = ref["type"]
        start = float(ref["start_s"])
        end = float(ref["end_s"])
        same_type = [e for e in events if e["type"] == label]
        margin = TOLERANCE_S if ref["kind"] == "point" else 0.0
        overlaps = [
            e
            for e in same_type
            if e["start_s"] <= end + margin and e["end_s"] >= start - margin
        ]
        row = dict(ref, overlapping_event_ids="|".join(str(e["id"]) for e in overlaps))
        if ref["kind"] == "manual":
            row["result"] = "manual_review_required"
        elif ref["kind"] == "interval":
            hard = [
                e
                for e in events
                if e["type"] == "hardened_deposits"
                and e["start_s"] <= end
                and e["end_s"] >= start
            ]
            settled = [
                e
                for e in events
                if e["type"] == "settled_deposits"
                and e["start_s"] <= end
                and e["end_s"] >= start
            ]
            row["settled_span_pct"] = round(
                100 * _span_coverage(settled, start, end) / (end - start), 1
            )
            row["hardened_span_pct"] = round(
                100 * _span_coverage(hard, start, end) / (end - start), 1
            )
            overlaps = hard + settled
            row["overlapping_event_ids"] = "|".join(str(e["id"]) for e in overlaps)
            covered = _span_coverage(overlaps, start, end)
            row.update(
                result="interval_overlap" if overlaps else "no_overlap",
                overlap_seconds=round(covered, 2),
                interval_coverage_pct=round(100 * covered / (end - start), 1),
            )
            summary.append(
                f"Deposits (settled or hardened): {len(overlaps)} overlapping event(s), "
                f"event spans cover {covered:.1f} / {end - start:.1f} s"
            )
        else:
            # Same-class +/-3 s reference windows in this demo are disjoint.
            candidates = [
                e
                for e in overlaps
                if e["id"] not in used and abs(e["time_s"] - start) <= TOLERANCE_S
            ]
            found = min(
                candidates, key=lambda e: abs(e["time_s"] - start), default=None
            )
            counts[label][1] += 1
            row["result"] = "no_peak_match"
            if found:
                used.add(found["id"])
                counts[label][0] += 1
                row.update(
                    result="peak_match",
                    matched_event_id=found["id"],
                    matched_time_s=found["time_s"],
                    delta_s=round(found["time_s"] - start, 2),
                )
        comparison.append(row)

    fields = list(references[0]) + [
        "result",
        "matched_event_id",
        "matched_time_s",
        "delta_s",
        "overlapping_event_ids",
        "overlap_seconds",
        "interval_coverage_pct",
        "settled_span_pct",
        "hardened_span_pct",
    ]
    with (out / "reference_check.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison)
    return [
        f"{key}: {hit}/{total} reference locations with same-class candidate frame within +/-3 s"
        for key, (hit, total) in counts.items()
    ] + summary
