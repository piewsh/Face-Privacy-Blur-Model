#!/usr/bin/env python3
"""
Enhanced Face & Text Blur for Construction Site Images
=======================================================
Multi-layer detection pipeline:
  1. YOLOv8n person detection → targeted face zone + chest logo zone
  2. Haar cascade face detection (frontal + profile)
  3. OpenCV DNN SSD face detector (multi-scale)
  4. YOLOv8n-based skin-colour face refinement
  5. EasyOCR text detection
  6. L&T logo detection via colour + contour matching

Usage:
  python face_text_blur_enhanced.py "testing image.JPG"
  python face_text_blur_enhanced.py "testing image.JPG" --logo logo.png
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ── Lazy imports ─────────────────────────────────────────────
def _ensure_pkg(name, pip_name=None):
    try:
        __import__(name)
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name or name, "-q"])

_ensure_pkg("ultralytics")
_ensure_pkg("easyocr")

from ultralytics import YOLO
import easyocr

# ═════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════

def blur_region(img, x1, y1, x2, y2, ksize=99, sigma=50):
    """Apply heavy Gaussian blur to a rectangular region."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    k = ksize | 1
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), sigma)


def pixelate_region(img, x1, y1, x2, y2, block_size=10):
    """Apply pixelation blur (stronger anonymization)."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if rh < 2 or rw < 2:
        return
    small = cv2.resize(roi, (max(1, rw // block_size), max(1, rh // block_size)),
                       interpolation=cv2.INTER_LINEAR)
    img[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)


def nms_boxes(boxes, iou_thresh=0.3):
    """Non-maximum suppression on [x1,y1,x2,y2] boxes."""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes, dtype=float)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(areas)
    keep = []
    while order.size > 0:
        i = order[-1]
        keep.append(i)
        order = order[:-1]
        if order.size == 0:
            break
        xx1 = np.maximum(x1[i], x1[order])
        yy1 = np.maximum(y1[i], y1[order])
        xx2 = np.minimum(x2[i], x2[order])
        yy2 = np.minimum(y2[i], y2[order])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order] - inter)
        order = order[iou <= iou_thresh]
    return boxes[keep].astype(int).tolist()


def expand_box(x1, y1, x2, y2, pad_pct=0.15, img_w=None, img_h=None):
    """Expand a bounding box by a percentage for safety margin."""
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_pct), int(bh * pad_pct)
    x1, y1 = x1 - px, y1 - py
    x2, y2 = x2 + px, y2 + py
    if img_w:
        x1, x2 = max(0, x1), min(img_w, x2)
    if img_h:
        y1, y2 = max(0, y1), min(img_h, y2)
    return x1, y1, x2, y2


def is_face_like(img, x1, y1, x2, y2):
    """Check if a region contains skin-like colours (filter false positives)."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return False
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Skin colour range in HSV
    lower1 = np.array([0, 30, 60])
    upper1 = np.array([25, 180, 255])
    lower2 = np.array([160, 30, 60])
    upper2 = np.array([180, 180, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = mask1 | mask2
    ratio = np.sum(mask > 0) / mask.size
    return ratio > 0.10  # at least 10% skin pixels


# ═════════════════════════════════════════════════════════════
# DETECTION STAGES
# ═════════════════════════════════════════════════════════════

def detect_persons_yolo(img, conf=0.30):
    """YOLOv8 person detection → face zone (top 18%) + chest logo zone."""
    print("\n[1/5] YOLOv8 person detection...")
    model = YOLO("yolov8n.pt")
    results = model(img, classes=[0], conf=conf, verbose=False)

    face_boxes = []
    chest_boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        bh = y2 - y1
        bw = x2 - x1

        # Face zone: top 18% of person bounding box (helmet + face)
        face_boxes.append([x1, y1, x2, y1 + int(bh * 0.18)])

        # Chest/logo zone: 18-50% height, centre 70% width
        cx = (x1 + x2) // 2
        cw = int(bw * 0.35)
        chest_boxes.append([cx - cw, y1 + int(bh * 0.18), cx + cw, y1 + int(bh * 0.50)])

    print(f"  Persons detected: {len(face_boxes)}")
    return face_boxes, chest_boxes


def detect_faces_haar(img):
    """Haar cascade face detection with skin-colour validation."""
    print("\n[2/5] Haar cascade face detection...")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    profile_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_profileface.xml')

    face_boxes = []

    # Frontal faces — stricter minNeighbors to reduce false positives
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=5, minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE)
    for (x, y, fw, fh) in faces:
        if is_face_like(img, x, y, x + fw, y + fh):
            x1, y1, x2, y2 = expand_box(x, y, x + fw, y + fh, 0.15, w, h)
            face_boxes.append([x1, y1, x2, y2])

    # Profile faces
    profiles = profile_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=5, minSize=(40, 40))
    for (x, y, fw, fh) in profiles:
        if is_face_like(img, x, y, x + fw, y + fh):
            x1, y1, x2, y2 = expand_box(x, y, x + fw, y + fh, 0.15, w, h)
            face_boxes.append([x1, y1, x2, y2])

    face_boxes = nms_boxes(face_boxes, 0.3)
    print(f"  Haar faces (skin-validated): {len(face_boxes)}")
    return face_boxes


def detect_faces_dnn(img):
    """OpenCV DNN SSD face detector — multi-scale for small/distant faces."""
    print("\n[3/5] OpenCV DNN face detection...")
    h, w = img.shape[:2]

    proto_path = Path(__file__).parent / "deploy.prototxt"
    model_path = Path(__file__).parent / "face_model.caffemodel"

    if not proto_path.exists():
        print("  Downloading DNN face model...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/master/"
            "samples/dnn/face_detector/deploy.prototxt",
            str(proto_path))
    if not model_path.exists():
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_3rdparty/raw/"
            "dnn_samples_face_detector_20170830/"
            "res10_300x300_ssd_iter_140000.caffemodel",
            str(model_path))

    net = cv2.dnn.readNetFromCaffe(str(proto_path), str(model_path))

    face_boxes = []
    for target_size in [300, 500]:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (target_size, target_size)),
            1.0, (target_size, target_size), (104, 177, 123))
        net.setInput(blob)
        dets = net.forward()
        for i in range(dets.shape[2]):
            conf = dets[0, 0, i, 2]
            if conf < 0.35:
                continue
            b = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            fx1, fy1, fx2, fy2 = b.astype(int)
            if is_face_like(img, fx1, fy1, fx2, fy2):
                fx1, fy1, fx2, fy2 = expand_box(fx1, fy1, fx2, fy2, 0.15, w, h)
                face_boxes.append([fx1, fy1, fx2, fy2])

    face_boxes = nms_boxes(face_boxes, 0.3)
    print(f"  DNN faces (skin-validated): {len(face_boxes)}")
    return face_boxes


def detect_text_ocr(img):
    """EasyOCR text detection with aggressive settings."""
    print("\n[4/5] EasyOCR text detection...")
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)

    # Run OCR with low thresholds for maximum recall
    results = reader.readtext(
        img, paragraph=False, min_size=6,
        contrast_ths=0.03, adjust_contrast=0.8,
        text_threshold=0.3, link_threshold=0.2, low_text=0.25,
        width_ths=0.7,
    )

    text_boxes = []
    for det in results:
        if len(det) < 3:
            continue
        bbox, text, conf = det
        if conf < 0.10:
            continue
        try:
            pts = np.array([[int(p[0]), int(p[1])] for p in bbox])
            x1, y1 = pts[:, 0].min(), pts[:, 1].min()
            x2, y2 = pts[:, 0].max(), pts[:, 1].max()
            pad = max(12, int((x2 - x1) * 0.12))
            text_boxes.append([x1 - pad, y1 - pad, x2 + pad, y2 + pad])
            print(f"    Text: '{text}' (conf={conf:.2f})")
        except Exception:
            pass

    print(f"  Text regions: {len(text_boxes)}")
    return text_boxes


def detect_lt_logos(img):
    """Detect L&T circular logos on safety vests using colour + shape analysis."""
    print("\n[5/5] L&T logo detection (colour + contour)...")
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    logo_boxes = []

    # L&T logo is dark (black/dark blue) circle on fluorescent yellow/orange vests
    # Detect dark circular regions on bright vest areas

    # Mask for bright vest colours (fluorescent yellow/green and orange)
    lower_yellow = np.array([20, 80, 120])
    upper_yellow = np.array([45, 255, 255])
    lower_orange = np.array([5, 100, 120])
    upper_orange = np.array([20, 255, 255])

    vest_mask = cv2.inRange(hsv, lower_yellow, upper_yellow) | \
                cv2.inRange(hsv, lower_orange, upper_orange)

    # Dilate vest region to include logos on the edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    vest_mask = cv2.dilate(vest_mask, kernel, iterations=2)

    # Find dark regions within vest areas (logo candidates)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold for dark regions (logos are typically dark on bright vests)
    _, dark_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Combine: dark regions that overlap with vest areas
    logo_candidate_mask = cv2.bitwise_and(dark_mask, vest_mask)

    # Clean up with morphological operations
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    logo_candidate_mask = cv2.morphologyEx(logo_candidate_mask, cv2.MORPH_CLOSE, kernel_small)
    logo_candidate_mask = cv2.morphologyEx(logo_candidate_mask, cv2.MORPH_OPEN, kernel_small)

    # Find contours that could be logos
    contours, _ = cv2.findContours(logo_candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Filter by area — logos should be medium-sized relative to image
        min_area = (w * h) * 0.0003  # at least 0.03% of image
        max_area = (w * h) * 0.015   # at most 1.5% of image
        if area < min_area or area > max_area:
            continue

        # Check circularity (logos are roughly circular)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.3:  # fairly circular
            continue

        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect_ratio = cw / ch if ch > 0 else 0
        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            continue

        # Add with generous padding
        pad = int(max(cw, ch) * 0.4)
        logo_boxes.append([x - pad, y - pad, x + cw + pad, y + ch + pad])

    logo_boxes = nms_boxes(logo_boxes, 0.3)
    print(f"  Logo candidates: {len(logo_boxes)}")
    return logo_boxes


def detect_logo_template(img, logo_path):
    """Multi-scale template matching for logo if template is provided."""
    if not logo_path or not os.path.exists(logo_path):
        return []

    print(f"  + Template matching with: {logo_path}")
    h, w = img.shape[:2]

    logo_raw = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if logo_raw is None:
        return []

    if logo_raw.shape[2] == 4:
        alpha = logo_raw[:, :, 3:4] / 255.0
        bgr = logo_raw[:, :, :3].astype(float)
        white = np.ones_like(bgr) * 255
        logo_bgr = (bgr * alpha + white * (1 - alpha)).astype(np.uint8)
    else:
        logo_bgr = logo_raw[:, :, :3]

    logo_gray = cv2.cvtColor(logo_bgr, cv2.COLOR_BGR2GRAY)
    logo_edges = cv2.Canny(logo_gray, 50, 150)
    lh, lw = logo_edges.shape

    work_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    work_edges = cv2.Canny(work_gray, 50, 150)

    found = []
    for scale_frac in np.linspace(0.03, 0.20, 45):
        new_w = int(w * scale_frac)
        new_h = int(new_w * lh / lw)
        if new_w < 10 or new_h < 10 or new_w > w or new_h > h:
            continue
        tmpl = cv2.resize(logo_edges, (new_w, new_h))
        result = cv2.matchTemplate(work_edges, tmpl, cv2.TM_CCOEFF_NORMED)
        locs = np.where(result >= 0.32)
        for col, row in zip(locs[1], locs[0]):
            pad = int(new_w * 0.25)
            found.append([col - pad, row - pad, col + new_w + pad, row + new_h + pad])

    unique = nms_boxes(found, 0.3)
    print(f"  Template logos: {len(unique)}")
    return unique


# ═════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════════════════════

def process_image(image_path, logo_path=None, output_path=None):
    """Full pipeline: detect and blur faces, text, logos."""
    print("=" * 60)
    print("  Enhanced Face & Text Blur Pipeline")
    print("=" * 60)

    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not load image: {image_path}")
        return

    H_orig, W_orig = image.shape[:2]
    print(f"Input: {image_path} ({W_orig}x{H_orig})")

    # Work at manageable resolution
    TARGET_W = 2000
    scale = TARGET_W / W_orig
    work = cv2.resize(image, (TARGET_W, int(H_orig * scale)),
                      interpolation=cv2.INTER_CUBIC)
    H, W = work.shape[:2]

    # ── Stage 1: YOLO person → face + chest zones ──
    yolo_face_boxes, chest_boxes = detect_persons_yolo(work)

    # ── Stage 2: Haar cascade faces ──
    haar_face_boxes = detect_faces_haar(work)

    # ── Stage 3: DNN SSD faces ──
    dnn_face_boxes = detect_faces_dnn(work)

    # ── Stage 4: Text detection ──
    text_boxes = detect_text_ocr(work)

    # ── Stage 5: Logo detection (colour-based + template) ──
    logo_boxes = detect_lt_logos(work)
    if logo_path:
        logo_boxes += detect_logo_template(work, logo_path)
        logo_boxes = nms_boxes(logo_boxes, 0.3)

    # ═══ APPLY BLURS ═══
    print("\n" + "─" * 40)
    print("Applying blurs...")

    # Merge all face boxes
    all_face_boxes = yolo_face_boxes + haar_face_boxes + dnn_face_boxes
    merged_faces = nms_boxes(all_face_boxes, iou_thresh=0.3)

    # Face blur: Gaussian + pixelation for strong anonymization
    for bx in merged_faces:
        blur_region(work, bx[0], bx[1], bx[2], bx[3], ksize=121, sigma=60)
        pixelate_region(work, bx[0], bx[1], bx[2], bx[3], block_size=12)

    # Chest/logo zone blur (lighter)
    for bx in chest_boxes:
        blur_region(work, bx[0], bx[1], bx[2], bx[3], ksize=81, sigma=35)

    # Text blur
    for bx in text_boxes:
        blur_region(work, bx[0], bx[1], bx[2], bx[3], ksize=81, sigma=40)

    # Logo blur
    for bx in logo_boxes:
        blur_region(work, bx[0], bx[1], bx[2], bx[3], ksize=81, sigma=40)

    # ── Save output ──
    final = cv2.resize(work, (W_orig, H_orig), interpolation=cv2.INTER_LANCZOS4)

    if not output_path:
        stem = Path(image_path).stem
        output_path = str(Path(image_path).parent / f"{stem}_blurred.jpg")

    cv2.imwrite(output_path, final, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\n{'=' * 60}")
    print(f"  ✅ DONE — Saved to: {output_path}")
    print(f"  Face regions blurred : {len(merged_faces)}")
    print(f"  Chest zones blurred  : {len(chest_boxes)}")
    print(f"  Text regions blurred : {len(text_boxes)}")
    print(f"  Logo regions blurred : {len(logo_boxes)}")
    print(f"{'=' * 60}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Face & Text Blur")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--logo", help="Path to logo template (PNG)", default=None)
    parser.add_argument("--output", "-o", help="Output path", default=None)
    args = parser.parse_args()

    process_image(args.image, args.logo, args.output)
