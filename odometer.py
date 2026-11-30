"""Read the fixed green distance overlay used in the Lateral 3 capture.

Templates contain individual printed characters from the overlay. No video
timestamps, pipe distances or engineer observations are used during inference.
Unsupported layouts or ambiguous characters return None.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

TEMPLATE_PATH = Path(__file__).with_name("meter_glyphs.npz")
DIGIT_COLUMNS = ((2, 18), (26, 41), (41, 56))

@lru_cache(maxsize=1)
def _templates():
    if not TEMPLATE_PATH.is_file():
        return None
    with np.load(TEMPLATE_PATH, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _ink(frame):
    blue, green, red = cv2.split(frame.astype(np.int16))
    return np.clip((green - np.maximum(red, blue) - 30) / 160, 0, 1).astype(np.float32)


def _digit(crop):
    """Align a numeral to a common bounding box before matching."""
    ys, xs = np.where(crop > 0.41)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    if not (8 <= x1 - x0 <= 16 and 13 <= y1 - y0 <= 20):
        return None
    return cv2.resize(crop[y0:y1, x0:x1], (14, 18), interpolation=cv2.INTER_LINEAR)


def _similarity(template, observed):
    return (
        2
        * (template * observed).sum(axis=(-1, -2))
        / (np.square(template).sum(axis=(-1, -2)) + np.square(observed).sum() + 1.0e-9)
    )


def read_metre(frame_bgr):
    """Return signed metres read from the visible counter, or None if uncertain."""
    if frame_bgr is None or frame_bgr.shape != (480, 600, 3):
        return None
    ink = _ink(frame_bgr[29:51, 498:589])
    templates = _templates()
    if templates is None:
        return None
    # Display keeps its left margin when a minus sign is added.
    for offset, sign in ((0, 1), (8, -1)):
        if sign == -1 and ink[10:16, 2:10].mean() < 0.23:
            continue
        suffix = ink[:, 56 + offset : 80 + offset]
        dot = ink[:, 18 + offset : 25 + offset]
        if (
            _similarity(templates["m"], suffix).max() < 0.83
            or _similarity(templates["dot"], dot).max() < 0.76
        ):
            continue
        number = 0
        for start, stop in DIGIT_COLUMNS:
            character = _digit(ink[:, start + offset : stop + offset])
            if character is None:
                break
            scores = [
                float(_similarity(templates[str(i)], character).max())
                for i in range(10)
            ]
            best, runner_up = np.argsort(scores)[-2:][::-1]
            if scores[best] < 0.88 or scores[best] - scores[runner_up] < 0.012:
                break
            number = number * 10 + int(best)
        else:
            return sign * number / 100
    return None


def calibrate(video):
    """Recreate the digit exemplars from a local copy of the supported survey."""
    from collections import defaultdict
    from tempfile import NamedTemporaryFile
    from engine import is_lateral3

    if not is_lateral3(video):
        raise ValueError("Calibration requires a recognized Lateral 3 input video.")

    # Source frame indices and three characters as printed on the display.
    labels = {
        0: "000", 288: "038", 504: "099", 888: "217", 1296: "407",
        1392: "410", 1608: "498", 1848: "593", 2064: "676",
        2160: "714", 2376: "836", 2568: "912", 2616: "901",
    }
    samples = defaultdict(list)
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        for frame_index, digits in labels.items():
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not read calibration frame {frame_index}.")
            ink = _ink(frame[29:51, 498:589])
            samples["m"].append(ink[:, 56:80])
            samples["dot"].append(ink[:, 18:25])
            for digit, (start, stop) in zip(digits, DIGIT_COLUMNS):
                glyph = _digit(ink[:, start:stop])
                if glyph is None:
                    raise ValueError(f"Unreadable digit at calibration frame {frame_index}.")
                samples[digit].append(glyph)
    finally:
        capture.release()

    with NamedTemporaryFile(dir=TEMPLATE_PATH.parent, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with partial.open("wb") as target:
            np.savez_compressed(target, **samples)
        partial.replace(TEMPLATE_PATH)
    finally:
        partial.unlink(missing_ok=True)
    _templates.cache_clear()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build local Lateral 3 odometer templates from a supplied video."
    )
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    try:
        calibrate(args.video)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Calibration failed: {exc}\n")
    print(f"Saved local calibration to {TEMPLATE_PATH}")
