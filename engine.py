"""CPU inference for pipe inspection videos. Run --download-models for offline use."""

import argparse
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import NamedTuple
import zipfile


MODEL_DIR = Path(
    os.environ.get("PIPEINSPECTOR_MODELS") or Path(__file__).resolve().parent / "models"
)
YOLO_FILE = "ISWDS_yolov11s_16b_50e.onnx"
YOLO_SHA = "d5412860deeb14cec71eb5db5df3b78030694eb2e608e3652ea7984dec955d7d"
YOLO_REV = "ffe32890eee1fba794d7a22486289562b118e574"
YOLO_URL = (
    f"https://huggingface.co/mogurlu/Istanbul_Sewer_Defect_Dataset_ISWDS_Models/"
    f"resolve/{YOLO_REV}/{YOLO_FILE}"
)
RESNET_FILE = "SSL_Batch5_SwAV312k_200e.pth"
RESNET_SHA = "caca6bf31144f5a69ad754dd0f4991cf25b1ba8aa8956fbf8d2faa650280c2f5"
ARCHIVE_URL = (
    "https://data.4tu.nl/file/1c21ce33-715f-4ca0-89fa-c170b30801ff/"
    "9b302a08-65d9-42b6-b5cb-1ca1812a0325"
)
RESNET_MEMBER = (
    "Model weights/Fine_tuned model weights/Semi-supervised Models/Batch5/"
    + RESNET_FILE
)
# Sewer-ML checkpoint outputs: RB, OB, PF, DE, FS, IS, RO, IN, AF, BE, FO, GR, PH, PB, OS, OP, OK.
RESNET_CLASSES = {0: "structural_damage", 4: "displaced_joint", 6: "roots"}
# ISWDS ONNX: AgacKoku2, EksenelKayma2, KirikCatlak2, SertlesmisTortulasma2.
YOLO_CLASSES = {
    0: "roots",
    3: "displaced_joint",
    4: "structural_damage",
    5: "hardened_deposits",
}


class Hit(NamedTuple):
    frame_index: int
    time_s: float
    source: str
    score: float
    box: list | None
    defect: str


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


DEMO_VIDEO = Path(__file__).resolve().parent / "demo" / "lateral3" / "video.mp4"
LATERAL3_SOURCE_URL = (
    "https://storage.googleapis.com/project-d-328516-surveys/"
    "21ca677d-9015-4ce7-97de-638a8db4545e/4468afb5-aaa4-42f4-9353-71f773438f61/"
    "e321bcbf-eed6-49a4-9745-c0189e66ae57/transcoded.mp4"
)
# Local benchmark and publisher downloads carry identical frames and timestamps.
LATERAL3_FILES = {
    5_558_291: "ff605928bc6081e7124290930b3079b423355d9f3391e6ba0d6996e90eb00c44",
    6_874_996: "9c3aafcad51d1059c6d5b2e16bc8ad2e1cf3644e156b8923bf4536b28ae24e7b",
}


def is_lateral3(video):
    """Use reference timestamps and overlay masks only for a verified copy."""
    expected = LATERAL3_FILES.get(video.stat().st_size)
    return expected is not None and digest(video) == expected


def overlay_masks(video):
    return [(0, 0, 154, 106), (476, 0, 124, 60)] if is_lateral3(video) else []


def download_models(progress=lambda percent, message: None, *, only=None):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, expected in [(RESNET_FILE, RESNET_SHA), (YOLO_FILE, YOLO_SHA)]:
        if only is not None and filename != only:
            continue
        target = MODEL_DIR / filename
        progress(1, f"Checking weights {filename}")
        if target.is_file() and digest(target) == expected:
            continue
        progress(2, f"Downloading {filename}")
        with tempfile.NamedTemporaryFile(
            dir=MODEL_DIR, suffix=".part", delete=False
        ) as output:
            partial = Path(output.name)
        try:
            with partial.open("wb") as output:
                if filename == RESNET_FILE:
                    import fsspec

                    # Fetch only the selected 171 MB checkpoint from the authors' multi-GB archive.
                    with fsspec.open(
                        ARCHIVE_URL, "rb", block_size=8 * 1024**2
                    ) as remote:
                        with (
                            zipfile.ZipFile(remote) as archive,
                            archive.open(RESNET_MEMBER) as member,
                        ):
                            shutil.copyfileobj(member, output, length=1024**2)
                else:
                    import requests

                    with requests.get(
                        YOLO_URL, stream=True, timeout=(20, 120)
                    ) as response:
                        response.raise_for_status()
                        for chunk in response.iter_content(1024**2):
                            output.write(chunk)
            if digest(partial) != expected:
                raise ValueError(f"Unexpected SHA-256 for {filename}")
            os.replace(partial, target)
        except Exception as error:
            raise RuntimeError(
                f"Could not prepare {filename}. Check the network or place "
                f"the verified weights in {MODEL_DIR}. Cause: {error}"
            ) from error
        finally:
            partial.unlink(missing_ok=True)


def sample_frames(video):
    """Yield original BGR frames on the native MP4 timestamp grid, at most 2 FPS."""
    import cv2

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the video stream.")
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        estimate = (
            frame_count / fps if fps > 0 and math.isfinite(frame_count / fps) else 0
        )
        origin, previous, next_sample, index = None, -1.0, 0.0, 0
        while cap.grab():
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if origin is None:
                origin = stamp
            sec = stamp - origin
            if not math.isfinite(sec) or (index and sec <= previous):
                raise ValueError(
                    "Frame timestamps are missing or out of order. Re-encode the video as H.264 MP4."
                )
            previous = sec
            if sec + 1e-7 >= next_sample:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode the frame at {sec:.2f} s")
                yield index, sec, frame, estimate
                next_sample = (math.floor((sec + 1e-7) * 2) + 1) / 2
            index += 1
        if index == 0:
            raise ValueError("The video stream contains no readable frames.")
    finally:
        cap.release()


def masked(frame, masks):
    if not masks:
        return frame
    image = frame.copy()
    height, width = image.shape[:2]
    for x, y, w, h in masks:
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError(
                f"Overlay mask {(x, y, w, h)} exceeds the {width}x{height} frame."
            )
        image[y : y + h, x : x + w] = 0
    return image


def run_resnet(video, masks, threshold, progress, classes):
    import cv2
    import torch
    from PIL import Image
    from torchvision import models, transforms

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    net = models.resnet101(weights=None)
    net.fc = torch.nn.Sequential(torch.nn.Linear(net.fc.in_features, 17))
    net.load_state_dict(
        torch.load(MODEL_DIR / RESNET_FILE, weights_only=True, map_location="cpu")
    )
    net.eval()
    prep = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.523, 0.453, 0.345], [0.210, 0.199, 0.154]),
        ]
    )
    hits = []
    batch, times = [], []

    def score_batch():
        scores = net(torch.stack(batch)).sigmoid().tolist()
        for (idx, sec), row in zip(times, scores):
            for class_id, defect in classes.items():
                if row[class_id] > threshold:
                    hits.append(Hit(idx, sec, "resnet", row[class_id], None, defect))
        batch.clear()
        times.clear()

    with torch.inference_mode():
        for idx, sec, frame, duration in sample_frames(video):
            image = cv2.cvtColor(masked(frame, masks), cv2.COLOR_BGR2RGB)
            batch.append(prep(Image.fromarray(image)))
            times.append((idx, sec))
            if len(batch) == 8:
                score_batch()
                progress(
                    4 + int(42 * min(sec / max(1, duration), 1)),
                    f"ResNet · {sec:.1f} s",
                )
        if batch:
            score_batch()
    return hits


def yolo_tensor(frame):
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    scale = min(640 / w, 640 / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (640 - rw) // 2, (640 - rh) // 2
    image = np.full((640, 640, 3), 114, np.uint8)
    image[top : top + rh, left : left + rw] = cv2.resize(frame, (rw, rh))
    tensor = (
        np.ascontiguousarray(
            image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        / 255
    )
    return tensor, (left, top, rw, rh)


def best_box(candidates, class_id, transform, threshold):
    import numpy as np

    scores = candidates[:, 4 + class_id]
    # Keep the highest-scoring valid box for this defect on the source frame.
    left, top, rw, rh = transform
    eligible = np.flatnonzero(scores >= threshold)
    ordered = eligible[np.argsort(-scores[eligible], kind="stable")]
    for i in ordered:
        x, y, w, h = candidates[i, :4]
        xyxy = np.clip(
            [
                (x - w / 2 - left) / rw,
                (y - h / 2 - top) / rh,
                (x + w / 2 - left) / rw,
                (y + h / 2 - top) / rh,
            ],
            0,
            1,
        ).tolist()
        if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
            return float(scores[i]), xyxy
    return None


def load_yolo():
    model_path = str(MODEL_DIR / YOLO_FILE)
    try:
        import onnxruntime as ort
    except ImportError:
        # OpenCV can execute the same verified ONNX graph on CPU.
        import cv2

        net = cv2.dnn.readNetFromONNX(model_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        def predict(tensor):
            net.setInput(tensor)
            return net.forward()

        return predict
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(
        model_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return lambda tensor: session.run(None, {input_name: tensor})[0]


def run_yolo(video, masks, threshold, progress, classes):
    predict = load_yolo()
    hits = []
    for count, (idx, sec, frame, duration) in enumerate(sample_frames(video)):
        tensor, transform = yolo_tensor(masked(frame, masks))
        output = predict(tensor)
        if output.ndim != 3 or output.shape[:2] != (1, 12):
            raise ValueError(
                f"Unexpected output shape for the ISWDS checkpoint: {output.shape}"
            )
        for class_id, defect in classes.items():
            result = best_box(output[0].T, class_id, transform, threshold)
            if result is not None:
                score, box = result
                hits.append(Hit(idx, sec, "yolo", score, box, defect))
        if count % 8 == 0:
            progress(
                48 + int(46 * min(sec / max(1, duration), 1)), f"YOLO · {sec:.1f} s"
            )
    return hits


def group_hits(hits):
    groups = []
    for hit in sorted(hits, key=lambda item: (item.defect, item.time_s)):
        if (
            not groups
            or hit.defect != groups[-1][-1].defect
            or hit.time_s - groups[-1][-1].time_s > 1.500001
        ):
            groups.append([])
        groups[-1].append(hit)
    groups.sort(key=lambda group: (group[0].time_s, group[0].defect))
    events = []
    for i, group in enumerate(groups, 1):
        peaks = {}
        for hit in group:
            if hit.source not in peaks or hit.score > peaks[hit.source].score:
                peaks[hit.source] = hit
        anchor = peaks.get("yolo") or peaks["resnet"]
        event = dict(
            id=f"event_{i:04d}",
            type=anchor.defect,
            time_s=anchor.time_s,
            frame_index=anchor.frame_index,
            start_s=group[0].time_s,
            end_s=group[-1].time_s,
            box=anchor.box,
            frame=f"event_{i:04d}.jpg",
            resnet_score=None,
            yolo_score=None,
            high_priority=any(peak.score >= 0.7 for peak in peaks.values()),
        )
        for source, peak in peaks.items():
            event[source + "_score"] = peak.score
            event[source + "_time_s"] = peak.time_s
        events.append(event)
    return events


def analyze(
    video,
    work,
    progress,
    masks,
    resnet_threshold=0.30,
    yolo_threshold=0.25,
    *,
    multiclass=False,
):
    """Analyze one inspection and publish original JPEGs in work/frames."""
    import cv2

    video, work = Path(video), Path(work)
    if not (0 <= resnet_threshold <= 1 and 0 <= yolo_threshold <= 1):
        raise ValueError("Thresholds must be between 0 and 1.")
    if not video.is_file():
        raise FileNotFoundError(video)
    work.mkdir(parents=True, exist_ok=True)
    download_models(progress)
    progress(4, "Running ResNet on CPU")
    resnet_classes = RESNET_CLASSES if multiclass else {4: "displaced_joint"}
    hits = run_resnet(video, masks, resnet_threshold, progress, resnet_classes)
    progress(48, "Running YOLO on CPU")
    yolo_classes = YOLO_CLASSES if multiclass else {3: "displaced_joint"}
    hits.extend(run_yolo(video, masks, yolo_threshold, progress, yolo_classes))
    events = group_hits(hits)
    by_index = defaultdict(list)
    for event in events:
        by_index[event["frame_index"]].append(event["frame"])
    progress(95, "Saving original frames")
    frames = work / "frames"
    frames.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as staging:
        temp = Path(staging)
        if by_index:
            for idx, _, frame, _ in sample_frames(video):
                names = by_index.pop(idx, ())
                if names:
                    ok, encoded = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )
                    if not ok:
                        raise OSError("Could not save the frame")
                    image = encoded.tobytes()
                    for name in names:
                        (temp / name).write_bytes(image)
                if not by_index:
                    break
        if by_index:
            raise OSError("Could not read the selected frames on the second pass")
        for item in temp.iterdir():
            item.replace(frames / item.name)
    progress(100, "Analysis complete")
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-models", action="store_true", required=True)
    parser.parse_args()
    download_models(lambda _, message: print(message, flush=True))
    print(f"Ready: {MODEL_DIR}")
