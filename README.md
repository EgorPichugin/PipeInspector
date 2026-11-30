# PipeInspector

PipeInspector turns a sewer CCTV recording into an illustrated PDF and a CSV of candidate defects. It samples two frames per second, runs three models on CPU, and groups repeated sightings into events. Each event has a timestamp, a defect category and an evidence frame that a reviewer can trace back to the video.

**[Watch the original Lateral 3 video](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4)** · **[Open the 25 pipeline findings](examples/lateral3/run/findings.csv)** · **[Read the engineer’s report](https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf#page=18)**

## Three findings in the original video

These events come from a saved run on the 114-second Lateral 3 recording. The video links open short sections of Drainify’s original CCTV. The event IDs, peak times and distances are from the [original findings CSV](examples/lateral3/run/findings.csv).

| Watch | Pipeline finding | What the engineer recorded |
| --- | --- | --- |
| [00:10–00:13 · roots](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4#t=10,13) | **YOLO11s**, `event_0006`. Peak **12.50 s**, counter **0.38 m**. | Roots at **0.38 m** (RMJ). The reference photograph aligns to **10.46 s**. |
| [00:54–00:57 · deposits](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4#t=54,57) | **RT-DETR v2**, `event_0017`. One sampled frame at **55.50 s**, counter **4.07 m**. | Settled deposits across **0.00–9.04 m**. This frame falls within that interval. |
| [01:05–01:08 · displaced joint](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4#t=65,68) | **ResNet-101**, `event_0019`. Peak **67.00 s**, counter **4.98 m**. | Displaced joint at **4.98 m** (JDM). The reference photograph aligns to **66.46 s**. |

One additional root candidate at [01:49](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4#t=108,111) (`event_0025`, peak 109.0 s) had no corresponding engineer observation inside the matching window. It remains a candidate for review.

## Engineer vs. pipeline on Lateral 3

The chart shows when the model response peaks relative to each of the engineer’s nine point observations. A match requires the same defect family and a peak within **±3 s** of the reference photograph.

![Point-by-point comparison for six displaced joints, two root observations and one fracture on Lateral 3](examples/lateral3/point-comparison.png)

| Engineer’s observations | Three-model result |
| --- | --- |
| 6 displaced joints | 6 matched. The pipeline proposed 11 joint events. |
| 2 root observations | 2 matched out of 4 root candidates. |
| 1 circumferential fracture | 1 match in the broader structural-damage category, out of 5 candidates. |
| 1 continuous interval of settled deposits | 5 candidate spans covered 99.5 of 111.0 seconds (89.6%). |
| Line deviation at 8.63 m | Requires manual review. It is outside the four automated categories. |

![Review workload: point candidates by defect family and time covered by the five deposit spans](examples/lateral3/review-workload.png)

The pipeline produced **20 point candidates**. Nine matched the reference and eleven remained for the operator to check. The threshold was selected on this recording, so these numbers describe one survey. Deposit coverage measures elapsed time inside grouped spans, which can include short gaps between detections. [Matching method and numerical results](examples/lateral3/README.md) · [Original engineer’s report, pp. 18–23](https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf#page=18)

## Run it

To reproduce the example, download the [original MP4](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4) and save it as `demo/lateral3/video.mp4`. You can also pass your own MP4 as an argument. Use 64-bit Python 3.11 or newer. From the repository root on Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

To analyze your own recording using the environment you just created:

```powershell
.\.venv\Scripts\python.exe main.py "C:\surveys\inspection.mp4" --output-dir "C:\surveys\reports"
```

The first run downloads the model weights from the authors and verifies their SHA-256 hashes. Subsequent runs use the local cache. Set `PIPEINSPECTOR_MODELS` to reuse an existing weights directory. PDF rendering requires Arial or DejaVu Sans.

When reproducing the Lateral 3 benchmark with a local copy of the survey, run `python odometer.py path/to/lateral3.mp4` once to enable distance readings from its green camera counter. Without calibration the timestamped report still works. [Benchmark instructions](bench/README.md)

## What each model contributes

| Model | Input | Role in the default profile |
| --- | --- | --- |
| **ResNet-101** | Four overlapping crops per sampled frame | Scores signs of displaced joints, structural damage, roots and settled deposits. Its highlighted rectangle identifies the crop that received the score. |
| **YOLO11s** | Four overlapping crops | Adds candidate root intrusions and their detector boxes. |
| **RT-DETR v2** | Full sampled frame | Adds settled-deposit candidates. Their scores are combined with the ResNet deposit scores. |

The default score cutoff is **0.05**. Each event keeps an evidence frame at its peak score. The report gives the model’s review priority; the engineer determines severity. [Model profile](recommended.json) · [Individual model experiments](bench/README.md)

## Output

Each run writes a timestamped directory under `results/`, or under the path passed to `--output-dir`.

| File | Contents |
| --- | --- |
| `inspection.pdf` | Review table and illustrated candidate findings |
| `findings.csv` | Event IDs, classes, time spans, peak times, model scores and relative paths to the evidence frames |
| `frames/` | Original frames for candidate review |
| `scores/` and `method.json` | Per-frame model outputs and the configuration used |
| `reference_check.csv` | Comparison generated when the input matches the known Lateral 3 recording |

`main.py --baseline` runs the earlier two-model configuration. The optional Windows interface (`Start.cmd`) also uses two models and supports reviewing displaced-joint candidates. The Lateral 3 results above came from the three-model CLI.

## Model credits and sample sources

- **ResNet-101.** The checkpoint comes from T. Yıldızlı, T. Jia, J. Langeveld and R. Taormina’s sewer defect classification work. The published weights are licensed under CC BY-NC-SA 4.0. [Weights and data](https://doi.org/10.4121/1c21ce33-715f-4ca0-89fa-c170b30801ff.v2) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **YOLO11s and RT-DETR v2.** M. Oğurlu and colleagues released their ISWDS checkpoints for noncommercial research. The YOLO11s ONNX export also carries an Ultralytics AGPL-3.0 notice. Weights are downloaded separately. [Model card](https://huggingface.co/mogurlu/Istanbul_Sewer_Defect_Dataset_ISWDS_Models) · [Paper](https://doi.org/10.3390/app152011096)
- **Lateral 3.** The reference observations come from Drainify’s *Residential survey* example. The figures above are drawn from numerical results. The original recording and survey photographs can be viewed through the provider. [Official survey examples](https://drainify.io/)
