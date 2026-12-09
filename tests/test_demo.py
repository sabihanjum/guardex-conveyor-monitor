import csv

from generate_demo import FPS, generate
from main import run_video


def test_generated_clip_counts_objects_and_tracks_belt_stop(tmp_path):
    source = tmp_path / "input.mp4"
    measurements = tmp_path / "measurements.csv"
    generate(source)

    summary = run_video(
        source,
        output_path=None,
        csv_path=measurements,
        pixels_per_meter=120.0,
        line_x=340,
        show=False,
    )

    assert summary["frames_processed"] == FPS * 18
    assert summary["count"] == 4
    with measurements.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    stopped = [float(row["belt_speed_mps"]) for row in rows if 4.8 <= float(row["time_s"]) <= 5.2]
    restarted = [float(row["belt_speed_mps"]) for row in rows if 8.0 <= float(row["time_s"]) <= 8.5]
    assert max(abs(speed) for speed in stopped) < 0.03
    assert all(0.16 <= speed <= 0.25 for speed in restarted)
