"""ResNet alternative for underexposed CCTV: CLAHE luminance + bounded gamma lift."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from baseline import DEMO, RESNET, engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEMO)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.video.resolve()
    masks = engine.overlay_masks(video)
    engine.download_models(only=engine.RESNET_FILE)
    start = perf_counter()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    net = models.resnet101(weights=None)
    net.fc = torch.nn.Sequential(torch.nn.Linear(net.fc.in_features, 17))
    net.load_state_dict(
        torch.load(
            engine.MODEL_DIR / engine.RESNET_FILE, weights_only=True, map_location="cpu"
        )
    )
    net.eval()
    prep = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.523, 0.453, 0.345], [0.210, 0.199, 0.154]),
        ]
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lut = np.rint(255 * np.power(np.arange(256) / 255, 0.65)).astype("uint8")
    dest = args.out / "resnet_luminance.csv"
    tmp = dest.with_suffix(".csv.tmp")
    with torch.inference_mode(), tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
        for _, sec, frame, _ in engine.sample_frames(video):
            lab = cv2.cvtColor(engine.masked(frame, masks), cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.LUT(clahe.apply(lab[:, :, 0]), lut)
            rgb = engine.masked(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), masks)
            scores = net(prep(Image.fromarray(rgb))[None]).sigmoid()[0].tolist()
            writer.writerows(
                [sec, label, scores[i], "", "", "", ""] for i, label in RESNET.items()
            )
    tmp.replace(dest)
    print(f"resnet_luminance: completed in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
