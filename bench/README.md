# Model experiments on Lateral 3

The normal inspection command is `python main.py video.mp4` from the repository root. It runs tiled ResNet-101, tiled YOLO11s and full-frame RT-DETR v2. The scripts below compare model configurations on a single sewer survey.

## Reproduce the three model scores

Download the [original Lateral 3 survey video](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4) and save it as `demo/lateral3/video.mp4`. The provider's MP4 has SHA-256 `9c3aafcad51d1059c6d5b2e16bc8ad2e1cf3644e156b8923bf4536b28ae24e7b`. Run the following commands from the repository root. The score files go into `results/benchmark/`.

```shell
python bench/resnet_tiles.py --out results/benchmark
python bench/yolo11s_tiles.py --out results/benchmark
python bench/rtdetr.py --out results/benchmark
python bench/compare.py results/benchmark --export
```

The comparison evaluates the available scores at thresholds 0.05, 0.10 and 0.25 against the engineer's reference for this video. The command exports `comparison.csv`, `all_point_matches.csv` and a `selected/` folder with the winning configuration from this particular sweep. The original experiment included additional models, so a smaller sweep may select a different configuration. The normal inspection command always reads the checked-in `recommended.json`.

The reference and thresholds were used to select the profile on this video. These results describe the demo and require independent inspections for validation.

### Optional distance readings

To reconstruct the green odometer calibration locally, run `python odometer.py demo/lateral3/video.mp4` before `python main.py demo/lateral3/video.mp4`. The calibration command extracts characters from 13 known frames of the supplied survey. The resulting `meter_glyphs.npz` stays local. Without this step, event times and engineer-reference matches remain available and OCR distance fields are blank.

| Script | Experiment |
| --- | --- |
| `baseline.py` | Whole-frame ResNet-101 and YOLO11s. |
| `resnet_tiles.py`, `yolo11s_tiles.py` | Four overlapping crops per sampled frame. |
| `resnet_luminance.py` | Contrast and exposure adjustment before ResNet inference. |
| `yolo11m.py` | Whole-frame YOLO11m detector. |
| `rtdetr_numeric.py`, `rtdetr.py` | Full-frame RT-DETR inference and conversion from numeric labels to defect types. |
| `sewerman.py` | Optional adapter for an external SewerMan checkout and its checkpoints. See `python bench/sewerman.py --help`. |

Scores are model outputs. The tiled ResNet writes the bounds of the highest-scoring crop. YOLO and RT-DETR write detector boxes. Grouped proposals and their selected evidence frames are the basis for the inspection PDF.
