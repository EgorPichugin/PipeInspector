"""Build a visual audit from reference-aligned source frames and independently selected candidates."""

import cv2
from PIL import Image, ImageDraw, ImageFont


def build_audit(out, video, details):
    canvas = Image.new("RGB", (740, 74 + len(details) * 175), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        heading = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        heading = small = ImageFont.load_default()
    draw.text((12, 8), "Lateral 3 | point-by-point audit", font=heading, fill="black")
    draw.text((250, 44), "Engineer photo time", font=small, fill="black")
    draw.text((495, 44), "Model candidate", font=small, fill="black")
    cap = cv2.VideoCapture(str(video))
    try:
        for i, row in enumerate(details):
            y = 74 + 175 * i
            draw.text(
                (12, y + 10), row["type"].replace("_", " "), font=small, fill="black"
            )
            draw.text(
                (12, y + 35),
                str(row["metres"]) + " m / " + row["code"],
                font=small,
                fill="black",
            )
            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                round(float(row["reference_s"]) * cap.get(cv2.CAP_PROP_FPS)),
            )
            ok, bgr = cap.read()
            if not ok:
                raise IOError("Cannot read reference time")
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            img.thumbnail((225, 140))
            canvas.paste(img, (250, y))
            draw.text(
                (250, y + 142), str(row["reference_s"]) + " s", font=small, fill="black"
            )
            if row["evidence"]:
                with Image.open(out / row["evidence"]) as source:
                    thumb = source.copy()
                thumb.thumbnail((225, 140))
                canvas.paste(thumb, (495, y))
                draw.text(
                    (495, y + 142),
                    str(row["candidate_s"]) + " s",
                    font=small,
                    fill="black",
                )
            else:
                draw.text((495, y + 55), "Missed", font=small, fill="#a52426")
    finally:
        cap.release()
    canvas.save(out / "point_audit.jpg", quality=92)
