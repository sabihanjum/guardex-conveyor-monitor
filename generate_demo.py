"""Generate a small, reproducible CCTV-style conveyor clip."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT, FPS, DURATION = 640, 360, 20, 18
PIXELS_PER_METER = 120.0


def belt_distance(time_s: float) -> float:
    """Horizontal belt travel in pixels; includes a realistic pause."""
    before_stop = min(time_s, 4.0) * 28.0
    after_stop = max(0.0, time_s - 5.5) * 24.0
    return before_stop + after_stop


def object_position(start_x: float, start_time: float, factor: float, t: float) -> float:
    if t <= start_time:
        return start_x
    travel = belt_distance(t) - belt_distance(start_time)
    return start_x + factor * travel


def make_texture() -> np.ndarray:
    rng = np.random.default_rng(42)
    texture = np.full((HEIGHT, WIDTH, 3), (77, 80, 79), dtype=np.uint8)
    noise = rng.normal(0, 4, (HEIGHT, WIDTH, 1))
    texture = np.clip(texture.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for x in range(-20, WIDTH + 40, 35):
        cv2.line(texture, (x, 95), (x + 30, 275), (102, 105, 104), 2)
    for y in range(110, 270, 24):
        cv2.line(texture, (45, y), (600, y + 8), (69, 72, 71), 1)
    return texture


def render_frame(texture: np.ndarray, t: float) -> np.ndarray:
    offset = int(round(belt_distance(t)))
    shifted = np.roll(texture, offset, axis=1)
    frame = np.full((HEIGHT, WIDTH, 3), (42, 43, 42), dtype=np.uint8)
    polygon = np.array([[54, 91], [584, 108], [607, 281], [39, 263]], dtype=np.int32)
    cv2.fillConvexPoly(frame, polygon, (75, 78, 77))
    belt_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(belt_mask, polygon, 255)
    frame[belt_mask > 0] = shifted[belt_mask > 0]
    cv2.line(frame, (54, 91), (584, 108), (130, 132, 130), 3)
    cv2.line(frame, (39, 263), (607, 281), (130, 132, 130), 3)

    objects = [
        (94.0, 1.0, 1.0, 147, (40, 125, 210)),
        (195.0, 2.2, 1.5, 147, (185, 95, 40)),
        (150.0, 7.2, 1.0, 205, (55, 170, 80)),
        (60.0, 8.0, 2.0, 230, (205, 180, 50)),
    ]
    for start_x, start_t, factor, y, color in objects:
        if t < start_t:
            continue
        x = int(round(object_position(start_x, start_t, factor, t)))
        # A soft shadow and a slightly beveled package make the clip less synthetic.
        cv2.rectangle(frame, (x + 3, y + 4), (x + 52, y + 40), (35, 36, 35), -1)
        cv2.rectangle(frame, (x, y), (x + 48, y + 34), color, -1)
        cv2.rectangle(frame, (x, y), (x + 48, y + 34), (215, 215, 210), 1)
        cv2.line(frame, (x + 24, y + 2), (x + 24, y + 32), (220, 215, 200), 2)

    # Subtle brightness drift, as from factory lighting and camera auto-exposure.
    brightness = 0.92 + 0.08 * (t / DURATION) + 0.025 * np.sin(t * 0.7)
    frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    return frame


def generate(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create demo video: {path}")
    texture = make_texture()
    try:
        for index in range(FPS * DURATION):
            writer.write(render_frame(texture, index / FPS))
    finally:
        writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_input.mp4"))
    args = parser.parse_args()
    generate(args.output)
    print(f"Generated {args.output} ({WIDTH}x{HEIGHT}, {FPS} fps, {DURATION}s)")


if __name__ == "__main__":
    main()
