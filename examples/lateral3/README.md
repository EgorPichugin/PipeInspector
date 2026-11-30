# Lateral 3 · Engineer comparison

The three-model pipeline flagged 25 events over a 114.29-second sewer survey. Twenty were point candidates and five were settled-deposit events. An engineer independently documented the inspection. The model combination and threshold were selected on this recording, so the figures below describe a **single tuned case**.

## Point observations

Each reference time comes from locating the engineer’s photograph in the video. Starting with the first reference point, the check selects the nearest unused model peak in the same defect family, within three seconds either way. The repeated roots record at 0.00 m uses the same photograph and counts once.

![Timestamp differences for all nine engineer point observations. Eight model peaks followed their reference photo and one preceded it.](point-comparison.png)

| Defect family | Engineer points | Pipeline point candidates | Paired | Additional |
| --- | ---: | ---: | ---: | ---: |
| Displaced joint | 6 | 11 | 6 | 5 |
| Roots | 2 | 4 | 2 | 2 |
| Fracture, compared with the broader structural-damage class | 1 | 5 | 1 | 4 |
| **Total** | **9** | **20** | **9** | **11** |

At **4.98 m** the reference photograph shows a displaced joint at **66.46 s**. The matching ResNet candidate, `event_0019`, peaks at **67.00 s**. The engineering grade and the precise damage type still require expert judgment. The eleven additional point candidates warrant a review of the video before assigning them a final status.

## Interval coverage

The engineer recorded settled deposits from **0.00 to 9.04 m**, corresponding to **0.46–111.46 s**. Five candidate spans overlapped this interval. Their combined duration inside the interval is **99.5 of 111.0 seconds (89.6%)**. Repeated observations can be grouped across short gaps, so this measures time covered by proposed events. At 55.5 s a single sampled frame produces one candidate of zero duration.

![Nine paired and eleven additional point candidates by category. Below, five deposit candidates cover 89.6 percent of the reference interval.](review-workload.png)

The engineer also recorded a line deviation at **8.63 m**. This class requires manual review and falls outside the automatic point comparison.

## Trace the figures

- [Candidate events](candidates.csv) — all 25 original event IDs, start/end/peak timestamps, selected model, score, review priority and distance when the video counter could be read.
- [Point matches](point-comparison.csv) — the reference and candidate time for each of the nine matched points. A positive difference means the model peak occurs later.
- [Reference measurements](../../demo/lateral3/reference.csv) and [comparison script](../../tools/plot_comparison.py) — inputs and matching rules for both figures. Run `python -m pip install matplotlib`, then `python tools/plot_comparison.py` from the repository root to rebuild the match table and PNGs.
- [Original survey and engineer’s report](https://drainify.io/) — choose **Residential survey** under **Report use cases**, then open the PDF. Look for item 3, inspection 1. The observations are on pages 18–19 and the survey photographs on pages 21–23.

The run used the [default three-model profile](../../recommended.json) with a score threshold of 0.05 and two sampled frames per second.
