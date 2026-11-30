# PipeInspector

PipeInspector automatically finds suspected defects in sewer inspection videos. It saves a frame and timestamp for each finding and puts them in an illustrated PDF for the engineer to review.

## A displaced pipe joint at 4.98 m

Watch where the two pipe sections meet as the camera passes the joint.

[![Three seconds of the original sewer CCTV showing the joint at 4.98 m](examples/lateral3/joint-4_98m/joint.gif)](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4#t=65,68)

| Engineer's report | PipeInspector's report |
| :---: | :---: |
| <img src="examples/lateral3/joint-4_98m/engineer.jpg" width="340" alt="Original engineer's photograph with the camera counter showing 4.98 metres"> | <img src="examples/lateral3/joint-4_98m/pipeline.jpg" width="340" alt="Frame selected by PipeInspector at 01:07, with the camera counter showing 4.98 metres and a dashed yellow box"> |
| **Displaced joint · 4.98 m**<br>The engineer recorded grade 3. | **Displaced joint · 4.98 m**<br>The pipeline selected this frame at **01:07**. |

The yellow box shows the part of the frame that ResNet scored. The clip and the engineer's photograph come from Drainify's *Lateral 3* survey.

[Original video](https://storage.googleapis.com/project-d-328516-surveys/21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4) · [Engineer's PDF, page 22](https://storage.googleapis.com/project-d-328516.appspot.com/reports/21ca677d-9015-4ce7-97de-638a8db4545e/75b93b3f-feaa-4bff-aa9e-cec0c257738e-c6a.pdf#page=22) · [Pipeline findings (CSV)](examples/lateral3/run/findings.csv)

## Run it on your video

From the repository root, use Python 3.11 or newer.

```shell
python -m pip install -r requirements.txt
python main.py "path/to/inspection.mp4"
```

The first run downloads the three models (ResNet-101, YOLO11s and RT-DETR v2). Open `inspection.pdf` in the new folder under `results/`. The same folder contains `findings.csv` and the saved frames.

[Example files and model credits](examples/lateral3/) · [Reproduce the Lateral 3 run](bench/README.md)
