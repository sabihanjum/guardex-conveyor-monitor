import cv2
import numpy as np

from Task2.detect_fruit import detect_instances


def make_test_image():
    image = np.full((480, 800, 3), (205, 205, 205), dtype=np.uint8)
    apples = [(95, 110), (230, 110), (365, 110), (500, 110), (635, 110)]
    oranges = [(95, 335), (230, 335), (365, 335), (500, 335), (635, 335)]
    for x, y in apples:
        cv2.circle(image, (x, y), 42, (20, 25, 220), -1)
        cv2.circle(image, (x, y), 42, (5, 5, 80), 2)
    for x, y in oranges:
        cv2.circle(image, (x, y), 42, (0, 140, 245), -1)
        cv2.circle(image, (x, y), 42, (0, 70, 140), 2)
    return image


def test_finds_and_labels_ten_color_separated_instances():
    annotated, detections = detect_instances(make_test_image())

    assert annotated.shape == (480, 800, 3)
    assert len(detections) == 10
    assert sum(d.label == "Apple" for d in detections) == 5
    assert sum(d.label == "Orange" for d in detections) == 5


def test_classifies_green_fruit_as_apple():
    image = np.full((300, 360, 3), (205, 205, 205), dtype=np.uint8)
    cv2.circle(image, (180, 150), 55, (55, 170, 80), -1)

    _, detections = detect_instances(image)

    assert len(detections) == 1
    assert detections[0].label == "Apple"


def test_splits_touching_instances():
    image = np.full((300, 360, 3), (205, 205, 205), dtype=np.uint8)
    cv2.circle(image, (135, 150), 46, (20, 25, 220), -1)
    cv2.circle(image, (215, 150), 46, (20, 25, 220), -1)

    _, detections = detect_instances(image)

    assert len(detections) == 2
    assert all(d.label == "Apple" for d in detections)


def test_finds_five_touching_oranges_with_circle_proposals():
    image = np.full((418, 626, 3), (250, 250, 250), dtype=np.uint8)
    centers = [(210, 120), (360, 120), (135, 280), (285, 280), (435, 280)]
    for center in centers:
        cv2.circle(image, center, 78, (0, 145, 245), -1)

    _, detections = detect_instances(image)

    assert len(detections) == 5
    assert all(d.label == "Orange" for d in detections)


def test_rejects_elongated_color_region_without_padding_artifacts():
    image = np.full((300, 360, 3), (205, 205, 205), dtype=np.uint8)
    cv2.rectangle(image, (80, 130), (280, 165), (20, 25, 220), -1)

    _, detections = detect_instances(image)

    assert detections == []
