"""Classical, color-and-shape fruit instance detector; no learned model is used."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    area: int


def _color_masks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    vivid = (saturation >= 55) & (value >= 35)
    red = (((hue <= 9) | (hue >= 170)) & vivid).astype(np.uint8) * 255
    orange = ((hue >= 10) & (hue <= 28) & vivid).astype(np.uint8) * 255
    return red, orange


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=2
    )


def _component_seeds(mask: np.ndarray) -> list[tuple[int, int]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    seeds: list[tuple[int, int]] = []
    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]
        if area < 180:
            continue
        component = (labels[y : y + height, x : x + width] == component_id).astype(
            np.uint8
        )
        distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        max_distance = float(distance.max())
        if max_distance < 5:
            continue
        neighborhood = max(5, int(round(max_distance * 0.7)) | 1)
        local_max = cv2.dilate(
            distance, np.ones((neighborhood, neighborhood), dtype=np.uint8)
        )
        peak_mask = (
            (distance >= local_max - 1e-3)
            & (distance >= max_distance * 0.52)
            & (component > 0)
        ).astype(np.uint8)
        peak_count, peak_labels, _, peak_centroids = (
            cv2.connectedComponentsWithStats(peak_mask, 8)
        )
        candidates = []
        for peak_id in range(1, peak_count):
            px, py = peak_centroids[peak_id]
            radius = float(
                distance[peak_labels == peak_id].max()
            )
            candidates.append((radius, int(round(px)), int(round(py))))
        candidates.sort(reverse=True)

        kept: list[tuple[float, int, int]] = []
        for radius, px, py in candidates:
            if all(
                math.hypot(px - kx, py - ky) >= 0.9 * min(radius, kradius)
                for kradius, kx, ky in kept
            ):
                kept.append((radius, px, py))
        if not kept:
            max_y, max_x = np.unravel_index(np.argmax(distance), distance.shape)
            seeds.append((x + int(max_x), y + int(max_y)))
        else:
            seeds.extend((x + px, y + py) for _, px, py in kept)
    return seeds


def detect_instances(
    image: np.ndarray, min_area: int | None = None
) -> tuple[np.ndarray, list[Detection]]:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR color image")
    height, width = image.shape[:2]
    red_mask, orange_mask = _color_masks(image)
    fruit_mask = _clean_mask(cv2.bitwise_or(red_mask, orange_mask))
    minimum_area = min_area if min_area is not None else max(180, int(height * width * 0.0007))

    seeds = _component_seeds(fruit_mask)
    if not seeds:
        return image.copy(), []

    markers = np.ones((height, width), dtype=np.int32)
    markers[fruit_mask > 0] = 0
    seed_radius = max(2, int(round(min(height, width) * 0.006)))
    for marker_id, (x, y) in enumerate(seeds, start=2):
        cv2.circle(markers, (x, y), seed_radius, marker_id, thickness=-1)

    cv2.watershed(image.copy(), markers)
    detections: list[Detection] = []
    for marker_id in range(2, len(seeds) + 2):
        region = ((markers == marker_id) & (fruit_mask > 0)).astype(np.uint8) * 255
        area = int(cv2.countNonZero(region))
        if area < minimum_area:
            continue
        contours, _ = cv2.findContours(
            region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect = box_width / max(box_height, 1)
        perimeter = cv2.arcLength(contour, True)
        circularity = (
            4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        )
        if not 0.4 <= aspect <= 2.5 or circularity < 0.2:
            continue

        red_pixels = cv2.countNonZero(cv2.bitwise_and(region, red_mask))
        orange_pixels = cv2.countNonZero(cv2.bitwise_and(region, orange_mask))
        label = "Apple" if red_pixels >= orange_pixels else "Orange"
        moments = cv2.moments(region)
        if moments["m00"] == 0:
            continue
        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        detections.append(
            Detection(label, (x, y, box_width, box_height), center, area)
        )

    detections.sort(key=lambda item: (item.center[1], item.center[0]))
    annotated = image.copy()
    for index, detection in enumerate(detections, start=1):
        x, y, box_width, box_height = detection.bbox
        color = (40, 220, 40) if detection.label == "Apple" else (0, 165, 255)
        cv2.rectangle(
            annotated, (x, y), (x + box_width, y + box_height), color, 2
        )
        cv2.putText(
            annotated,
            f"{detection.label} {index}",
            (x, max(18, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated, detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input photograph")
    parser.add_argument(
        "--output",
        type=Path,
        help="Annotated output image (default: <input>_labeled.png)",
    )
    parser.add_argument("--min-area", type=int, help="Minimum fruit-region area")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    annotated, detections = detect_instances(image, args.min_area)
    output = args.output or args.image.with_name(f"{args.image.stem}_labeled.png")
    if not cv2.imwrite(str(output), annotated):
        raise OSError(f"Could not write annotated image: {output}")
    print(
        json.dumps(
            {
                "count": len(detections),
                "detections": [asdict(detection) for detection in detections],
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
