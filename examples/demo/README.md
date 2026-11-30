# Synthetic video demo

This six-second camera pass shows a procedurally generated cylindrical pipe with joint seams, a patch of branching roots and textured sediment along its base. The video, poster and PDF images originate from the [scene generator](../../tools/make_demo.py).

[![Evidence frame with the detector box for the candidate at 3.5 seconds](demo-poster.jpg)](demo-input.mp4)

[Play the input video](demo-input.mp4) · [Open the generated PDF](demo-inspection.pdf) · [Inspect the CSV](findings.csv) · [View the original evidence frame](frames/event_0001.jpg)

## What the models returned

The standard CLI sampled 12 frames at two frames per second and ran ResNet-101, YOLO11s and RT-DETR v2. After grouping the scores, it saved one **settled deposits** candidate. The event spans 3.0–4.5 seconds, with a peak RT-DETR v2 score of 0.093 at 3.5 seconds. The [run profile](method.json) uses a 0.05 threshold.

The box in the poster is drawn from the coordinates in the CSV. It falls on the simulated roots near the top of the pipe, while the generator places sediment at the bottom. This is an example of a candidate that a reviewer would reject. The root and displaced-joint categories produced no report entries. For a comparison with an engineer on actual footage, see [Lateral 3](../lateral3/README.md).

## Reproduce

After installing the project's dependencies, run these commands from the repository root:

```shell
python main.py examples/demo/demo-input.mp4
```

The new run includes `inspection.pdf`, `findings.csv`, an original evidence image and the individual models’ scores. To render the input clip again, install FFmpeg with the `libx264` encoder and run:

```shell
python tools/make_demo.py examples/demo/demo-input.mp4
```
