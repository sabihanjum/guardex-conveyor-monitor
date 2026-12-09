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


def _color_masks(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    vivid = (saturation >= 55) & (value >= 35)
    red = (((hue <= 12) | (hue >= 170)) & vivid).astype(np.uint8) * 255
    orange = ((hue >= 13) & (hue <= 28) & vivid).astype(np.uint8) * 255
    green = ((hue >= 29) & (hue <= 90) & vivid).astype(np.uint8) * 255
    return red, orange, green


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=2
    )


def _component_seeds(
    mask: np.ndarray, min_component_area: int
) -> list[tuple[int, int, int]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    seeds: list[tuple[int, int, int]] = []
    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]
        if area < min_component_area:
            continue
        component = (labels[y : y + height, x : x + width] == component_id).astype(
            np.uint8
        )
        padded = cv2.copyMakeBorder(
            component, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
        )
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
        max_distance = float(distance.max())
        if max_distance < 5:
            continue
        neighborhood = min(101, max(5, int(round(max_distance * 0.7)) | 1))
        local_max = cv2.dilate(
            distance, np.ones((neighborhood, neighborhood), dtype=np.uint8)
        )
        peak_mask = (
            (distance >= local_max - 1e-3)
            & (distance >= max_distance * 0.52)
            & (padded > 0)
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
            seeds.append(
                (x + int(max_x) - 1, y + int(max_y) - 1, component_id)
            )
        else:
            seeds.extend(
                (x + px - 1, y + py - 1, component_id)
                for _, px, py in kept
            )
    return seeds


def _circle_detections(
    image: np.ndarray,
    fruit_mask: np.ndarray,
    red_mask: np.ndarray,
    orange_mask: np.ndarray,
    green_mask: np.ndarray,
    component_labels: np.ndarray,
) -> tuple[list[Detection], set[int]]:
    height, width = image.shape[:2]
    min_dimension = min(height, width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_size = max(5, int(round(min_dimension * 0.02)) | 1)
    gray = cv2.medianBlur(gray, blur_size)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_dimension * 0.16),
        param1=100,
        param2=30,
        minRadius=max(8, int(min_dimension * 0.08)),
        maxRadius=max(9, int(min_dimension * 0.25)),
    )
    if circles is None:
        return [], set()

    candidates: dict[int, list[Detection]] = {}
    for circle_x, circle_y, radius in circles[0]:
        center_x, center_y, radius = (
            int(round(circle_x)),
            int(round(circle_y)),
            int(round(radius)),
        )
        x1, x2 = max(0, center_x - radius), min(width, center_x + radius + 1)
        y1, y2 = max(0, center_y - radius), min(height, center_y + radius + 1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        disk = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
        disk_area = int(np.count_nonzero(disk))
        if disk_area == 0:
            continue
        local_fruit = (fruit_mask[y1:y2, x1:x2] > 0) & disk
        if np.count_nonzero(local_fruit) / disk_area < 0.45:
            continue

        component_id = int(component_labels[center_y, center_x])
        if component_id == 0:
            patch = component_labels[
                max(0, center_y - 4) : min(height, center_y + 5),
                max(0, center_x - 4) : min(width, center_x + 5),
            ]
            component_ids, counts = np.unique(patch[patch > 0], return_counts=True)
            if not len(component_ids):
                continue
            component_id = int(component_ids[int(np.argmax(counts))])

        red_pixels = np.count_nonzero(
            (red_mask[y1:y2, x1:x2] > 0) & disk
        )
        orange_pixels = np.count_nonzero(
            (orange_mask[y1:y2, x1:x2] > 0) & disk
        )
        green_pixels = np.count_nonzero(
            (green_mask[y1:y2, x1:x2] > 0) & disk
        )
        label = "Apple" if red_pixels + green_pixels >= orange_pixels else "Orange"
        bbox = (
            max(0, center_x - radius),
            max(0, center_y - radius),
            min(width, center_x + radius) - max(0, center_x - radius),
            min(height, center_y + radius) - max(0, center_y - radius),
        )
        candidates.setdefault(component_id, []).append(
            Detection(
                label,
                bbox,
                (float(center_x), float(center_y)),
                disk_area,
            )
        )

    detections = []
    circle_components = set()
    for component_id, proposals in candidates.items():
        proposals.sort(key=lambda proposal: proposal.area, reverse=True)
        kept: list[Detection] = []
        for proposal in proposals:
            proposal_radius = math.sqrt(proposal.area / math.pi)
            duplicate_index = next(
                (
                    index
                    for index, existing in enumerate(kept)
                    if math.dist(proposal.center, existing.center)
                    < 1.3
                    * min(
                        proposal_radius,
                        math.sqrt(existing.area / math.pi),
                    )
                ),
                None,
            )
            if duplicate_index is not None:
                existing = kept[duplicate_index]
                x1 = min(existing.bbox[0], proposal.bbox[0])
                y1 = min(existing.bbox[1], proposal.bbox[1])
                x2 = max(
                    existing.bbox[0] + existing.bbox[2],
                    proposal.bbox[0] + proposal.bbox[2],
                )
                y2 = max(
                    existing.bbox[1] + existing.bbox[3],
                    proposal.bbox[1] + proposal.bbox[3],
                )
                total_area = existing.area + proposal.area
                center = (
                    (existing.center[0] * existing.area + proposal.center[0] * proposal.area)
                    / total_area,
                    (existing.center[1] * existing.area + proposal.center[1] * proposal.area)
                    / total_area,
                )
                kept[duplicate_index] = Detection(
                    existing.label,
                    (x1, y1, x2 - x1, y2 - y1),
                    center,
                    total_area,
                )
                continue
            kept.append(proposal)
        if len(kept) >= 3:
            detections.extend(kept)
            circle_components.add(component_id)
    return detections, circle_components


def detect_instances(
    image: np.ndarray, min_area: int | None = None
) -> tuple[np.ndarray, list[Detection]]:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR color image")
    output_image = image
    original_height, original_width = image.shape[:2]
    scale = min(1.0, 1600.0 / max(original_height, original_width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (round(original_width * scale), round(original_height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    height, width = image.shape[:2]
    red_mask, orange_mask, green_mask = _color_masks(image)
    fruit_mask = _clean_mask(
        cv2.bitwise_or(cv2.bitwise_or(red_mask, orange_mask), green_mask)
    )
    minimum_area = min_area if min_area is not None else max(180, int(height * width * 0.0007))
    seeds = _component_seeds(fruit_mask, minimum_area)
    _, component_labels = cv2.connectedComponents(fruit_mask, 8)
    circle_detections, circle_components = _circle_detections(
        image, fruit_mask, red_mask, orange_mask, green_mask, component_labels
    )
    detections: list[Detection] = circle_detections
    seeds = [seed for seed in seeds if seed[2] not in circle_components]
    if not seeds and not detections:
        return output_image.copy(), []

    markers = np.ones((height, width), dtype=np.int32)
    markers[fruit_mask > 0] = 0
    seed_radius = max(2, int(round(min(height, width) * 0.006)))
    seed_counts: dict[int, int] = {}
    for _, _, component_id in seeds:
        seed_counts[component_id] = seed_counts.get(component_id, 0) + 1
    for marker_id, (x, y, _) in enumerate(seeds, start=2):
        cv2.circle(markers, (x, y), seed_radius, marker_id, thickness=-1)

    cv2.watershed(image.copy(), markers)
    for marker_id in range(2, len(seeds) + 2):
        component_id = seeds[marker_id - 2][2]
        if seed_counts[component_id] == 1:
            region = (component_labels == component_id).astype(np.uint8) * 255
        else:
            region = (
                (markers == marker_id) & (component_labels == component_id)
            ).astype(np.uint8) * 255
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
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        hull_area = cv2.contourArea(hull)
        circularity = (
            4.0 * math.pi * hull_area / (perimeter * perimeter)
            if perimeter > 0
            else 0
        )
        if not 0.4 <= aspect <= 2.5 or circularity < 0.2:
            continue

        red_pixels = cv2.countNonZero(cv2.bitwise_and(region, red_mask))
        green_pixels = cv2.countNonZero(cv2.bitwise_and(region, green_mask))
        orange_pixels = cv2.countNonZero(cv2.bitwise_and(region, orange_mask))
        label = "Apple" if red_pixels + green_pixels >= orange_pixels else "Orange"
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

    scale_x = original_width / width
    scale_y = original_height / height
    detections = [
        Detection(
            detection.label,
            (
                round(detection.bbox[0] * scale_x),
                round(detection.bbox[1] * scale_y),
                round(detection.bbox[2] * scale_x),
                round(detection.bbox[3] * scale_y),
            ),
            (detection.center[0] * scale_x, detection.center[1] * scale_y),
            round(detection.area * scale_x * scale_y),
        )
        for detection in detections
    ]
    detections.sort(key=lambda item: (item.center[1], item.center[0]))
    annotated = output_image.copy()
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
