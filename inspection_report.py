"""Portable inspection PDF. Input is the inference output and original keyframes."""
import ast
from functools import lru_cache
import math
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw, ImageFont


LABELS = {
    "displaced_joint": "Displaced joint",
    "roots": "Root intrusion",
    "structural_damage": "Structural damage",
    "hardened_deposits": "Hardened deposits",
    "settled_deposits": "Settled deposits",
    "deposits": "Deposits",
    "line_deviation": "Line deviation",
}
TEXT, MUTED, ACCENT = "#142d3d", "#496371", "#176a63"
SIZE = (1240, 1754)  # A4 at 150 dpi


@lru_cache()
def font(size, bold=False):
    choices = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf") if bold else (
        "arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf")
    for name in choices:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Install Arial or DejaVu Sans to render the inspection report.")


def put(draw, x, y, text, size, color=TEXT, bold=False, max_width=None):
    face = font(size, bold)
    value = str(text)
    if max_width and draw.textlength(value, font=face) > max_width:
        while value and draw.textlength(value + "…", font=face) > max_width:
            value = value[:-1]
        value += "…"
    draw.text((x, y), value, fill=color, font=face, anchor="lt")


def clock(seconds):
    deciseconds = round(float(seconds) * 10)
    minutes, remainder = divmod(deciseconds, 600)
    return f"{minutes:02d}:{remainder / 10:04.1f}"


def distance(row):
    value = row.get("distance_m")
    return f"{float(value):.2f} m" if value not in (None, "") and math.isfinite(float(value)) else "—"


def priority(row):
    if row.get("source") == "manual":
        return "Manual"
    if row.get("high_priority") or row.get("priority") == "high":
        return "High"
    return "Review"


def label(row):
    return LABELS.get(row["type"], row["type"].replace("_", " "))


def populate_distances(out, rows):
    """Read the on-screen odometer where its display can be recognized."""
    import cv2
    import numpy as np
    from odometer import read_metre

    for row in rows:
        if row.get("distance_m") not in (None, ""):
            continue
        name = row.get("original_jpeg") or Path("frames") / row["frame"]
        with Image.open(Path(out) / name) as source:
            frame = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
        metres = read_metre(frame)
        row.update(distance_m=metres, distance_source="video_overlay" if metres is not None else "")
    return rows


def mark_region(image, row):
    box = row.get("box") or row.get("box_xyxy_normalized")
    if isinstance(box, str):
        box = None if box in ("null", "None", "") else ast.literal_eval(box)
    if not box:
        return image
    crop = (row.get("source_model") or row.get("model")) == "resnet_tiles"
    width, height = image.size
    left, top, right, bottom = [
        max(0, min(size - 1, round(coord * size)))
        for coord, size in zip(box, (width, height, width, height))
    ]
    draw = ImageDraw.Draw(image)
    color = "#ffcf35" if crop else "#40efbf"
    if crop:
        for x in range(left, right, 22):
            for y in (top, bottom):
                draw.line((x, y, min(x + 13, right), y), fill=color, width=5)
        for y in range(top, bottom, 22):
            for x in (left, right):
                draw.line((x, y, x, min(y + 13, bottom)), fill=color, width=5)
    else:
        draw.rectangle((left, top, right, bottom), outline=color, width=5)
    caption = "ResNet crop" if crop else "Detector box"
    face = font(19, True)
    draw.rectangle((5, height - 30, 20 + draw.textlength(caption, font=face), height - 3), fill="#18282c")
    draw.text((10, height - 27), caption, font=face, fill=color)
    return image


def write_inspection_report(out, video, events, *, method="ResNet-101 + YOLO11s",
                            scope=("displaced_joint", "roots", "structural_damage", "hardened_deposits")):
    """Write inspection.pdf. Each event supplies type, times and the relative original JPEG."""
    out = Path(out)
    video = Path(video)
    rows = sorted(events, key=lambda event: (float(event["start_s"]), event["type"]))
    if rows and not any("distance_m" in row for row in rows):
        populate_distances(out, rows)
    rows_per_sheet, photos_per_sheet = 18, 6
    table_pages = max(1, math.ceil(len(rows) / rows_per_sheet))
    photo_pages = math.ceil(len(rows) / photos_per_sheet)
    total_pages = table_pages + photo_pages
    filename = out / "inspection.pdf"

    def sheet(pageno, title):
        page = Image.new("RGB", SIZE, "white")
        draw = ImageDraw.Draw(page)
        draw.rectangle((0, 0, SIZE[0], 13), fill=ACCENT)
        put(draw, 64, 64, "PipeInspector   /   CCTV review", 25, ACCENT, True)
        put(draw, 64, 126, title, 47, TEXT, True)
        put(draw, 64, 200, str(video.name), 28, MUTED, max_width=1100)
        draw.line((64, 1662, 1176, 1662), fill="#c4d2d5", width=2)
        put(draw, 64, 1688, "Pipeline-generated inspection report", 21, MUTED)
        put(draw, 1030, 1688, f"{pageno} / {total_pages}", 21, MUTED)
        return page, draw

    def render_pages():
        for section in range(table_pages):
            page, draw = sheet(section + 1, "Findings for review")
            put(draw, 64, 278, f"Events for review   {len(rows)}", 33, TEXT, True)
            put(draw, 64, 334, f"Models   {method}", 25, MUTED, max_width=1100)
            class_line = "Candidate classes   "
            y = 375
            for kind in scope:
                name = LABELS.get(kind, kind).lower()
                if draw.textlength(class_line + name, font=font(22)) > 1100:
                    put(draw, 64, y, class_line.rstrip(), 22, MUTED)
                    class_line = ""
                    y += 27
                class_line += name + ", "
            put(draw, 64, y, class_line.rstrip(", ") + ".", 22, MUTED)
            put(draw, 64, y + 40, "Some defects may be missed. An engineer must assess severity and line deviations.", 22, MUTED)
            draw.rectangle((64, 490, 1176, 553), fill="#e6f0ef")
            xs = (79, 315, 580, 853, 1022)
            for x, heading in zip(xs, ("ID", "Candidate class", "Video time", "Distance", "Review priority")):
                put(draw, x, 511, heading, 22, ACCENT, True)
            for offset, row in enumerate(rows[section * rows_per_sheet:(section + 1) * rows_per_sheet]):
                y = 580 + offset * 56
                event_id = str(row["id"])
                id_size = 23
                while id_size > 10 and draw.textlength(event_id, font=font(id_size)) > 222:
                    id_size -= 1
                put(draw, xs[0], y, event_id, id_size)
                span = clock(row["start_s"])
                if float(row["end_s"]) != float(row["start_s"]):
                    span += " – " + clock(row["end_s"])
                for x, cell, width in zip(xs[1:], (label(row), span, distance(row), priority(row)), (253, 265, 154, 151)):
                    put(draw, x, y, cell, 23, max_width=width)
                draw.line((64, y + 38, 1176, y + 38), fill="#dce4e6")
            if not rows:
                put(draw, 79, 590, "The models flagged no events at the selected thresholds.", 24)
            put(draw, 64, 1611, "Distance is read from the saved frame. A dash means the reading was unavailable.", 22, MUTED)
            yield page

        for section in range(photo_pages):
            page, draw = sheet(table_pages + section + 1, "Evidence frames")
            for offset, row in enumerate(rows[section * photos_per_sheet:(section + 1) * photos_per_sheet]):
                x, y = 64 + (offset % 2) * 575, 269 + (offset // 2) * 450
                name = row.get("original_jpeg") or Path("frames") / row["frame"]
                with Image.open(out / name) as source:
                    picture = mark_region(source.convert("RGB"), row)
                picture.thumbnail((536, 322), Image.Resampling.LANCZOS)
                draw.rectangle((x, y, x + 535, y + 321), fill="#112127")
                page.paste(picture, (x + (536 - picture.width) // 2, y + (322 - picture.height) // 2))
                picture.close()
                put(draw, x, y + 336, label(row), 27, TEXT, True, 536)
                put(draw, x, y + 371, row["id"], 20, MUTED, max_width=536)
                caption = f"{clock(row['time_s'])}   •   {distance(row)}   •   {priority(row)}"
                selected_score = next((row[key] for key in ("score", "yolo_score", "resnet_score")
                                       if row.get(key) not in (None, "")), None)
                if selected_score is not None:
                    caption += f"   •   Score {float(selected_score):.2f}"
                put(draw, x, y + 404, caption, 21, MUTED, max_width=536)
            yield page

    # Append one page at a time and publish the completed PDF in one rename.
    with tempfile.TemporaryDirectory(dir=out) as tempdir:
        folder = Path(tempdir)
        pdf = folder / filename.name
        for index, page in enumerate(render_pages()):
            try:
                page.save(pdf, "PDF", append=index > 0, resolution=150.0, quality=88,
                          title="PipeInspector – Findings for review")
            finally:
                page.close()
        pdf.replace(filename)
    return filename
