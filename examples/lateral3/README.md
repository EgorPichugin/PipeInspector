# Lateral 3 inspection

[View the video clip and both report frames](../../README.md#a-displaced-pipe-joint-at-498-m)

The engineer recorded a grade 3 displaced joint at **4.98 m**. The original photograph appears on page 22, labelled `JDM. 4.98m`, and the observation is on page 19. PipeInspector selected a frame at **67.00 s** for the same finding (`event_0019`). Its distance reading came from the counter in the video.

| Example file | Where it came from |
| --- | --- |
| [Three-second GIF](joint-4_98m/joint.gif) | 01:05–01:08 of Drainify's original Lateral 3 CCTV recording. |
| [Engineer's photograph](joint-4_98m/engineer.jpg) | The original JPEG embedded in the survey PDF, page 22, bottom left. |
| [PipeInspector's frame](joint-4_98m/pipeline.jpg) | The image for `event_0019` on page 6 of the saved pipeline report. The yellow dashed box marks the crop selected by ResNet. |

[Original MP4](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4) · [Engineer's observations](https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf#page=19) · [Engineer’s photographs](https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf#page=22) · [Drainify sample surveys](https://drainify.io/)

## Saved run

The [findings CSV](run/findings.csv) contains all 25 candidates from the 114-second survey. Nine of the 20 point candidates matched an engineer's observation of the same defect family within three seconds. The other eleven point candidates remained for review. The five remaining candidates were intervals of settled deposits. The threshold was chosen using this same video.

[Run configuration](run/method.json) · [Per-frame model scores](run/scores/) · [Point matches](point-comparison.csv) · [Engineer's reference observations](../../demo/lateral3/reference.csv) · [Reproduction and distance calibration](../../bench/README.md)

## Model credits

- **ResNet-101** uses the sewer defect classification weights published by T. Yildizli, T. Jia, J. Langeveld and R. Taormina under CC BY-NC-SA 4.0. [Weights and data](https://doi.org/10.4121/1c21ce33-715f-4ca0-89fa-c170b30801ff.v2) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **YOLO11s and RT-DETR v2** use ISWDS checkpoints published by M. Ogurlu and colleagues for noncommercial research. The YOLO11s ONNX export also carries an Ultralytics AGPL-3.0 notice. [Model card](https://huggingface.co/mogurlu/Istanbul_Sewer_Defect_Dataset_ISWDS_Models) · [Paper](https://doi.org/10.3390/app152011096)
