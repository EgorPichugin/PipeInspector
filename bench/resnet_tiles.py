"""Multi-scale alternative: score four overlapping 65%-width/height crops per sample."""

import argparse
import csv
from pathlib import Path
import time

import cv2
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
    start = time.perf_counter()
    torch.set_num_threads(3)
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
    target = args.out / "resnet_tiles.csv"
    temp = target.with_suffix(".csv.tmp")
    count = 0
    with torch.inference_mode(), temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "type", "score", "x1", "y1", "x2", "y2"])
        for _, sec, bgr, _ in engine.sample_frames(video):
            image = Image.fromarray(
                cv2.cvtColor(engine.masked(bgr, masks), cv2.COLOR_BGR2RGB)
            )
            w, h = image.size
            dw, dh = max(1, round(w * 0.65)), max(1, round(h * 0.65))
            crops = [
                prep(image.crop((x, y, x + dw, y + dh)))
                for y in (0, h - dh)
                for x in (0, w - dw)
            ]
            scores, winners = net(torch.stack(crops)).sigmoid().max(dim=0)
            origins = [(x, y) for y in (0, h - dh) for x in (0, w - dw)]
            for k, label in RESNET.items():
                x, y = origins[int(winners[k])]
                writer.writerow(
                    [
                        sec,
                        label,
                        float(scores[k]),
                        x / w,
                        y / h,
                        (x + dw) / w,
                        (y + dh) / h,
                    ]
                )
            count += 1
    temp.replace(target)
    print(
        f"resnet_tiles: {count} samples, {time.perf_counter() - start:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
