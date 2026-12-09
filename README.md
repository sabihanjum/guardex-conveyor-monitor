# Guardex conveyor monitor demo

This project recreates a fixed, slightly off-angle factory conveyor at 640x360 and 20 fps. It produces three live measurements: total objects crossing a virtual line, each visible object's estimated speed, and belt speed.

## Run

```powershell
python -m pip install -r requirements.txt
python generate_demo.py
python main.py --video demo_input.mp4 --output demo_output.mp4 --csv measurements.csv --line-x 340
```

Add `--show` to display the annotated video live. Press `q` to close the preview. The CLI prints a JSON summary when processing finishes.

To use a local camera, pass its index (for example `python main.py --video 0 --show`). An RTSP stream can be passed as the `--video` value. For real footage, set `--pixels-per-meter` using a known distance on the belt and set `--line-x` to a clear count line. The default scale is for the generated clip, not a real camera.

## Approach

- MOG2 background subtraction, morphology, and contour-size/aspect filters detect moving packages without a neural-network inference cost. For this demo's colored packages, a simple HSV saturation mask is preferred when enough saturated pixels are present; low-saturation scenes fall back to MOG2.
- A nearest-predicted-centroid tracker assigns lightweight IDs. If one foreground region contains two predicted tracks, it treats the region as a short merge/occlusion and keeps both tracks alive for up to five seconds instead of counting the joined blob as a new object.
- A virtual line crossing increments the count once per track. Object speed is smoothed displacement over recent observations, converted from pixels/second with the known belt-plane scale.
- Farneback optical flow measures horizontal motion of textured belt pixels. A temporal median reduces noise; near-zero flow is reported as a stopped belt.
- The generated clip includes mild exposure drift, a belt stop/restart, uneven spacing, different package speeds, and a brief touching/merge case.

## Operational notes

The demo is a calibrated, single-camera proof of concept, not a universal detector. Background subtraction can struggle with objects left stationary for a long time, severe shadows, belt texture changes, and objects that remain merged longer than the occlusion timeout. HSV segmentation is only useful where object and belt colors separate; tune or disable it for other scenes. A plant deployment should validate the ROI, lighting, camera vibration, and scale on recorded footage; mask belt edges and reflections; and tune thresholds from representative shifts. If package appearance varies too much for background subtraction, use a small quantized detector trained on the site's objects, then retain the same tracking, counting-line, and optical-flow stages. Belt-plane calibration should account for perspective (for example, separate scales by image row or a homography). Use a confidence/unknown state rather than treating weak flow or a lost track as a reliable measurement.

## Files

- `main.py`: video processing, tracking, speed estimation, annotated output, and CSV export.
- `generate_demo.py`: deterministic synthetic CCTV-style footage generator.
- `demo_input.mp4`: generated test footage.
- `demo_output.mp4`: annotated result video.
- `measurements.csv`: per-frame count and speed estimates.
