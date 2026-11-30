"""Render an original synthetic sewer CCTV clip. Requires NumPy, OpenCV and FFmpeg."""

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np


WIDTH, HEIGHT, FPS, SECONDS = 640, 480, 24, 6
ATLAS_W, ATLAS_H, PIXELS_PER_METRE = 1200, 2048, 128


def wall_texture():
    """Build a seamless cylindrical texture with pipe joints, sediment and roots."""
    rng = np.random.default_rng(87)
    yy, xx = np.indices((ATLAS_H, ATLAS_W), dtype=np.float32)
    angle = xx * (2 * np.pi / ATLAS_W)
    distance = yy / PIXELS_PER_METRE
    surface = np.full((ATLAS_H, ATLAS_W), 145.0, dtype=np.float32)
    for rows, cols, strength in [(24, 36, 16), (100, 160, 10), (480, 700, 9)]:
        grid = rng.standard_normal((rows, cols)).astype(np.float32)
        noise = cv2.resize(grid, (ATLAS_W, ATLAS_H), interpolation=cv2.INTER_CUBIC)
        surface += strength * noise
    surface += rng.normal(0, 5, surface.shape).astype(np.float32)
    phase = (distance + 0.017 * np.sin(3 * angle) + 0.006 * np.cos(11 * angle)) % 1.5
    seam = np.minimum(phase, 1.5 - phase)
    surface *= 1 - 0.72 * np.exp(-((seam / 0.026) ** 2))
    surface += 17 * np.exp(-(((phase - 0.048) / 0.023) ** 2))
    sediment = np.clip((np.sin(angle) - 0.82 + 0.04 * np.sin(distance * 7)) * 5, 0, 1)
    grains = rng.standard_normal(surface.shape)
    surface = surface * (1 - 0.28 * sediment) + sediment * grains * 10
    texture = np.stack([surface * 0.78 - sediment * 6, surface * 0.91, surface * 1.05], axis=-1)
    texture = np.uint8(np.clip(texture, 0, 255))

    def draw_root(x, y, direction, length, thickness):
        points = [(round(x), round(y))]
        for _ in range(length):
            direction += rng.normal(0, 0.13)
            x += 2.8 * np.cos(direction)
            y += 2.8 * np.sin(direction)
            points.append((round(x), round(y)))
        curve = np.asarray(points, dtype=np.int32)
        cv2.polylines(texture, [curve + (2, 2)], False, (62, 70, 84), thickness + 2, cv2.LINE_AA)
        cv2.polylines(texture, [curve], False, (111, 152, 181), thickness, cv2.LINE_AA)
        if thickness >= 3:
            for fraction in (0.48, 0.78):
                i = int(length * fraction)
                dx, dy = curve[i] - curve[i - 1]
                fork_angle = np.arctan2(dy, dx) + rng.choice([-0.68, 0.68])
                draw_root(*curve[i], fork_angle, round(length * 0.47), thickness - 2)

    for _ in range(13):
        draw_root(rng.uniform(945, 995), rng.uniform(570, 583),
                  rng.uniform(0.4, 2.7), rng.integers(11, 36), rng.integers(2, 6))
    return texture


def frames(texture):
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    for i in range(FPS * SECONDS):
        t = i / FPS
        dx = (x - WIDTH * 0.50) / 350 - 0.04 * np.sin(t * 0.9)
        dy = (y - HEIGHT * 0.48) / 350 + 0.024 * np.cos(t * 0.7)
        cx, cy = 0.09 * np.sin(t * 0.6), 0.14
        # Positive intersection of the camera ray with the unit cylinder.
        length_sq = np.maximum(dx * dx + dy * dy, 1e-7)
        dot = dx * cx + dy * cy
        depth = (np.sqrt(dot * dot + length_sq * (1 - cx * cx - cy * cy)) - dot) / length_sq
        angle = np.arctan2(cy + depth * dy, cx + depth * dx)
        tex_x = np.mod(angle * (ATLAS_W / (2 * np.pi)), ATLAS_W).astype(np.float32)
        tex_y = ((depth + 0.5 + 0.61 * t) * PIXELS_PER_METRE).astype(np.float32)
        colour = cv2.remap(texture, tex_x, tex_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        light = (0.14 + 1.52 / (1 + (depth / 2.8) ** 1.7)) * np.exp(-depth / 16)
        light *= 0.90 + 0.10 * np.cos(angle + 0.7)
        yield np.uint8(np.clip(colour * light[..., None], 0, 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames(wall_texture()):
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the video.")


if __name__ == "__main__":
    main()
