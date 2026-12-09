"""Lightweight conveyor monitoring with OpenCV background subtraction and optical flow."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque

import cv2
import numpy as np


@dataclass
class Track:
    track_id: int
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    last_seen: float
    samples: Deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=12)
    )
    counted: bool = False
    missed_frames: int = 0
    merged_since: float | None = None

    def __post_init__(self) -> None:
        self.samples.append((self.last_seen, self.center[0], self.center[1]))

    def velocity(self) -> tuple[float, float]:
        if len(self.samples) < 2:
            return 0.0, 0.0
        first = self.samples[0]
        last = self.samples[-1]
        elapsed = last[0] - first[0]
        if elapsed <= 0:
            return 0.0, 0.0
        return (last[1] - first[1]) / elapsed, (last[2] - first[2]) / elapsed

    def predict(self, now: float) -> tuple[float, float]:
        vx, vy = self.velocity()
        elapsed = max(0.0, now - self.last_seen)
        return self.center[0] + vx * elapsed, self.center[1] + vy * elapsed

    def speed_mps(self, pixels_per_meter: float) -> float:
        vx, vy = self.velocity()
        return math.hypot(vx, vy) / pixels_per_meter


class ConveyorMonitor:
    def __init__(
        self,
        pixels_per_meter: float,
        line_x: int | None = None,
        belt_roi: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.pixels_per_meter = pixels_per_meter
        self.line_x = line_x
        self.belt_roi = belt_roi
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=30, detectShadows=False
        )
        self.tracks: dict[int, Track] = {}
        self.next_track_id = 1
        self.total_count = 0
        self.previous_gray: np.ndarray | None = None
        self.belt_flow_samples: Deque[float] = deque(maxlen=10)

    @staticmethod
    def _center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
        x, y, width, height = bbox
        return x + width / 2.0, y + height / 2.0

    def _detect(self, frame: np.ndarray, now: float) -> list[tuple[int, int, int, int]]:
        learning_rate = 0.04 if now < 1.0 else 0.001
        mask = self.subtractor.apply(frame, learningRate=learning_rate)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturated_objects = cv2.inRange(hsv, (0, 55, 35), (179, 255, 255))
        if cv2.countNonZero(saturated_objects) >= 300:
            mask = saturated_objects
        if self.belt_roi is not None:
            x1, y1, x2, y2 = self.belt_roi
            roi_mask = np.zeros_like(mask)
            roi_mask[y1:y2, x1:x2] = 255
            mask = cv2.bitwise_and(mask, roi_mask)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=2
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 300 <= area <= 20000:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            ratio = width / max(height, 1)
            if not 0.45 <= ratio <= 4.5 or width < 18 or height < 14:
                continue
            detections.append((x, y, width, height))
        return detections

    @staticmethod
    def _contains_with_margin(
        bbox: tuple[int, int, int, int], point: tuple[float, float], margin: int = 10
    ) -> bool:
        x, y, width, height = bbox
        return (
            x - margin <= point[0] <= x + width + margin
            and y - margin <= point[1] <= y + height + margin
        )

    def _update_tracks(
        self,
        detections: list[tuple[int, int, int, int]],
        now: float,
        fps: float,
    ) -> None:
        predicted = {key: track.predict(now) for key, track in self.tracks.items()}
        merged_detections: set[int] = set()
        merged_tracks: set[int] = set()
        for index, bbox in enumerate(detections):
            enclosed = [
                track_id
                for track_id, point in predicted.items()
                if self._contains_with_margin(bbox, point)
            ]
            if len(enclosed) >= 2:
                merged_detections.add(index)
                merged_tracks.update(enclosed)
                for track_id in enclosed:
                    track = self.tracks[track_id]
                    if track.merged_since is None:
                        track.merged_since = now

        available = set(self.tracks) - merged_tracks
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set(merged_detections)
        candidates = []
        for detection_index, bbox in enumerate(detections):
            if detection_index in merged_detections:
                continue
            center = self._center(bbox)
            for track_id in available:
                point = predicted[track_id]
                distance = math.hypot(center[0] - point[0], center[1] - point[1])
                if distance <= 75:
                    candidates.append((distance, track_id, detection_index))
        for _, track_id, detection_index in sorted(candidates):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            track = self.tracks[track_id]
            bbox = detections[detection_index]
            center = self._center(bbox)
            previous_x = track.center[0]
            track.center = center
            track.bbox = bbox
            track.last_seen = now
            track.samples.append((now, center[0], center[1]))
            track.missed_frames = 0
            track.merged_since = None
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)
            self._check_crossing(track, previous_x, center[0])

        for track_id, track in list(self.tracks.items()):
            if track_id in matched_tracks:
                continue
            if track_id in merged_tracks:
                point = predicted[track_id]
                previous_x = track.center[0]
                track.center = point
                track.last_seen = now
                track.missed_frames += 1
                self._check_crossing(track, previous_x, point[0])
                if now - (track.merged_since or now) > 5.0:
                    del self.tracks[track_id]
            else:
                track.missed_frames += 1
                if track.missed_frames > max(1, int(fps * 1.0)):
                    del self.tracks[track_id]

        for index, bbox in enumerate(detections):
            if index in matched_detections:
                continue
            center = self._center(bbox)
            track = Track(self.next_track_id, center, bbox, now)
            self.tracks[self.next_track_id] = track
            self.next_track_id += 1

    def _check_crossing(self, track: Track, previous_x: float, current_x: float) -> None:
        if (
            self.line_x is not None
            and not track.counted
            and previous_x < self.line_x <= current_x
        ):
            track.counted = True
            self.total_count += 1

    def _estimate_belt_speed(self, gray: np.ndarray, fps: float) -> float | None:
        if self.previous_gray is None or self.belt_roi is None:
            self.previous_gray = gray
            return None
        x1, y1, x2, y2 = self.belt_roi
        flow_scale = 0.5
        prev_roi = cv2.resize(
            self.previous_gray[y1:y2, x1:x2],
            None,
            fx=flow_scale,
            fy=flow_scale,
            interpolation=cv2.INTER_AREA,
        )
        curr_roi = cv2.resize(
            gray[y1:y2, x1:x2],
            None,
            fx=flow_scale,
            fy=flow_scale,
            interpolation=cv2.INTER_AREA,
        )
        flow = cv2.calcOpticalFlowFarneback(
            prev_roi, curr_roi, None, 0.5, 2, 15, 2, 5, 1.1, 0
        )
        horizontal = flow[:, :, 0]
        vertical = flow[:, :, 1]
        texture = cv2.Sobel(prev_roi, cv2.CV_32F, 1, 0, ksize=3)
        valid = (np.abs(texture) > 6) & (np.abs(vertical) < 2.5)
        values = horizontal[valid]
        if values.size < 30:
            self.previous_gray = gray
            return None
        dx_per_frame = float(np.median(values)) / flow_scale
        self.belt_flow_samples.append(dx_per_frame)
        smoothed_dx = float(np.mean(self.belt_flow_samples))
        speed = smoothed_dx * fps / self.pixels_per_meter
        if abs(speed) < 0.015:
            speed = 0.0
        self.previous_gray = gray
        return speed

    def process(
        self, frame: np.ndarray, frame_index: int, fps: float
    ) -> tuple[np.ndarray, dict[str, object]]:
        now = frame_index / fps
        if self.line_x is None:
            self.line_x = frame.shape[1] // 2
        if self.belt_roi is None:
            height, width = frame.shape[:2]
            self.belt_roi = (int(width * 0.12), int(height * 0.3), int(width * 0.9), int(height * 0.8))

        detections = self._detect(frame, now)
        self._update_tracks(detections, now, fps)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        belt_speed = self._estimate_belt_speed(gray, fps)

        output = frame.copy()
        x1, y1, x2, y2 = self.belt_roi
        cv2.rectangle(output, (x1, y1), (x2, y2), (80, 160, 80), 1)
        cv2.line(output, (self.line_x, y1), (self.line_x, y2), (0, 0, 255), 2)
        cv2.putText(
            output,
            f"Passed: {self.total_count}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        belt_text = "--" if belt_speed is None else f"{belt_speed:.2f} m/s"
        cv2.putText(
            output,
            f"Belt: {belt_text}",
            (18, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        speeds = {}
        for track_id, track in self.tracks.items():
            x, y, width, height = track.bbox
            color = (0, 220, 0) if track.counted else (0, 190, 255)
            cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
            speed = track.speed_mps(self.pixels_per_meter)
            speeds[str(track_id)] = speed
            label = f"#{track_id} {speed:.2f} m/s"
            cv2.putText(
                output,
                label,
                (x, max(y - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
        return output, {
            "count": self.total_count,
            "belt_speed_mps": belt_speed,
            "object_speeds_mps": speeds,
        }


def run_video(
    video_path: Path | str | int,
    output_path: Path | None,
    csv_path: Path | None,
    pixels_per_meter: float,
    line_x: int | None,
    show: bool,
) -> dict[str, object]:
    capture = cv2.VideoCapture(
        video_path if isinstance(video_path, int) else str(video_path)
    )
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = (int(width * 0.1), int(height * 0.3), int(width * 0.92), int(height * 0.8))
    monitor = ConveyorMonitor(pixels_per_meter, line_x=line_x, belt_roi=roi)

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path}")

    csv_file = csv_writer = None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["time_s", "count", "belt_speed_mps", "object_speeds_mps"])

    frame_index = 0
    last_metrics: dict[str, object] = {}
    belt_samples: list[float] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            annotated, metrics = monitor.process(frame, frame_index, fps)
            last_metrics = metrics
            if metrics["belt_speed_mps"] is not None:
                belt_samples.append(float(metrics["belt_speed_mps"]))
            if writer is not None:
                writer.write(annotated)
            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        f"{frame_index / fps:.3f}",
                        metrics["count"],
                        metrics["belt_speed_mps"],
                        json.dumps(metrics["object_speeds_mps"]),
                    ]
                )
            if show:
                cv2.imshow("Guardex Conveyor Monitor", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if show:
            cv2.destroyAllWindows()

    return {
        "frames_processed": frame_index,
        "count": monitor.total_count,
        "belt_speed_mps_median": (
            float(np.median(belt_samples)) if belt_samples else None
        ),
        "last_object_speeds_mps": last_metrics.get("object_speeds_mps", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        required=True,
        help="Input file, camera index (for example 0), or RTSP URL",
    )
    parser.add_argument("--output", type=Path, help="Write an annotated MP4")
    parser.add_argument("--csv", type=Path, help="Write per-frame measurements")
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=120.0,
        help="Calibration from a known length on the belt (default: 120)",
    )
    parser.add_argument("--line-x", type=int, help="Count line x-coordinate in pixels")
    parser.add_argument("--show", action="store_true", help="Display live output")
    args = parser.parse_args()
    if args.pixels_per_meter <= 0:
        parser.error("--pixels-per-meter must be positive")
    source: str | int = int(args.video) if args.video.isdecimal() else args.video
    result = run_video(
        source,
        args.output,
        args.csv,
        args.pixels_per_meter,
        args.line_x,
        args.show,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
