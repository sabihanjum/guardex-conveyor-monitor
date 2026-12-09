# Task 2: classical fruit instance detection

This folder contains a no-training, no-pretrained-model OpenCV approach. It uses HSV color ranges to propose red/green apples and oranges, then morphology to suppress speckles and close minor gaps. It checks classic Hough-circle proposals against the color mask for groups of round objects, merging duplicate circle proposals; distance-transform peaks plus watershed are the fallback for splitting connected regions. Region area, aspect ratio, circularity, and the dominant fruit color decide whether a region is a match. Each accepted instance receives a box and label in the output image.

Images wider or taller than 1600 pixels are downscaled for processing; reported boxes are mapped back to the original image size.

## Run on your photo

Take a clear, well-lit photo with 4-5 red apples and 4-5 oranges, preferably against a plain contrasting background with small gaps between items. Save it as `fruit_photo.jpg`, then run from the project root:

```powershell
python Task2\detect_fruit.py fruit_photo.jpg --output Task2\fruit_photo_labeled.png
```

The script prints the count and bounding boxes as JSON. It also writes an annotated image. To use a non-default minimum region area:

```powershell
python Task2\detect_fruit.py fruit_photo.jpg --min-area 500
```

## Why this classical approach

- **Search:** threshold likely red and orange colors in HSV, where hue is less sensitive than RGB to moderate brightness changes.
- **Describe:** use connected color regions, distance-transform peaks for likely fruit centers, and watershed to separate touching regions.
- **Match:** retain regions with plausible size, aspect ratio, and roundness; classify each by the larger red/orange pixel vote.

This is intended for a controlled tabletop photograph, not arbitrary factory scenes. Lighting, white balance, green/yellow apples, patterned backgrounds, and fruit with similar colors can break simple color rules. Inspect the result, tune HSV and minimum-area thresholds for the photo, and avoid treating this as a general detector. No ML model or model weights are used.
