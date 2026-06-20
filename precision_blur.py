#!/usr/bin/env python3
"""
Precision Face & Text Blur for Construction Site Images
=========================================================
GOAL: Blur ONLY faces and text — nothing else. Keep the rest crisp.

Detection pipeline:
  1. MediaPipe Face Detection (Tasks API, short + full range)
  2. OpenCV DNN SSD face detector (multi-scale)
  3. Haar cascade (frontal + profile) with strict skin validation
  4. EasyOCR text detection with TIGHT bounding boxes
  5. Optional logo template matching

Usage:
  python precision_blur.py "testing image.JPG"
  python precision_blur.py "testing image.JPG" --logo logo.png
  python precision_blur.py "testing image.JPG" --debug
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ── Ensure packages ──────────────────────────────────────────
def _ensure(name, pip_name=None):
    try:
        __import__(name)
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name or name, "-q"])

_ensure("mediapipe")
_ensure("easyocr")

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import easyocr

# ═════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════

def blur_rect(img, x1, y1, x2, y2, strength=3):
    """Heavy Gaussian blur on a tight rectangle — guaranteed unreadable."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    rw, rh = x2 - x1, y2 - y1
    # Adaptive kernel: at least 1/3 of the region size, minimum 31
    k = max(31, int(max(rw, rh) * 0.5)) | 1
    sigma = k * 0.6
    # Multiple passes for guaranteed heavy blur
    blurred = roi.copy()
    for _ in range(strength):
        blurred = cv2.GaussianBlur(blurred, (k, k), sigma)
    img[y1:y2, x1:x2] = blurred


def blur_face(img, x1, y1, x2, y2):
    """HEAVY face blur: pixelation + multi-pass Gaussian — face is unrecognizable.
    Uses elliptical mask so only the face oval is blurred, not the full rectangle."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    rw, rh = x2 - x1, y2 - y1
    if rw < 6 or rh < 6:
        return

    roi = img[y1:y2, x1:x2].copy()

    # Step 1: Pixelate (downscale to ~6x6 pixels then upscale)
    block = max(3, min(rw, rh) // 6)
    small = cv2.resize(roi, (max(1, rw // block), max(1, rh // block)),
                       interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

    # Step 2: Heavy Gaussian on top of pixelation (3 passes)
    k = max(31, int(max(rw, rh) * 0.5)) | 1
    sigma = k * 0.6
    blurred = pixelated
    for _ in range(3):
        blurred = cv2.GaussianBlur(blurred, (k, k), sigma)

    # Step 3: Elliptical mask — only blur the face oval
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.ellipse(mask, (rw // 2, rh // 2), (rw // 2, rh // 2), 0, 0, 360, 255, -1)
    # Feather edges for smooth transition
    fk = max(5, int(min(rw, rh) * 0.15)) | 1
    mask_f = cv2.GaussianBlur(mask.astype(np.float32), (fk, fk), fk * 0.3) / 255.0
    mask_3 = np.stack([mask_f] * 3, axis=-1)

    img[y1:y2, x1:x2] = (blurred * mask_3 + roi * (1.0 - mask_3)).astype(np.uint8)


def nms_boxes(boxes, iou_thresh=0.3):
    """Non-maximum suppression."""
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


def expand_box(x1, y1, x2, y2, pad_pct, img_w, img_h):
    """Expand bounding box by percentage."""
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_pct), int(bh * pad_pct)
    return max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py)


def has_skin(img, x1, y1, x2, y2, threshold=0.08):
    """Check if region has enough skin-like pixels."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return False
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 25, 50]), np.array([25, 200, 255]))
    m2 = cv2.inRange(hsv, np.array([160, 25, 50]), np.array([180, 200, 255]))
    ratio = (np.sum(m1 > 0) + np.sum(m2 > 0)) / m1.size
    return ratio > threshold


def download_mediapipe_model(dest_dir):
    """Download the MediaPipe BlazeFace short-range model."""
    model_path = dest_dir / "blaze_face_short_range.tflite"
    if not model_path.exists():
        print("  Downloading MediaPipe face model...")
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "face_detector/blaze_face_short_range/float16/latest/"
               "blaze_face_short_range.tflite")
        urllib.request.urlretrieve(url, str(model_path))
    return str(model_path)


# ═════════════════════════════════════════════════════════════
# FACE DETECTION — Layer 1: MediaPipe Tasks API
# ═════════════════════════════════════════════════════════════

def detect_faces_mediapipe(img):
    """MediaPipe face detection — very tight, accurate bounding boxes."""
    print("\n[1/4] MediaPipe face detection...")
    h, w = img.shape[:2]
    face_boxes = []

    model_path = download_mediapipe_model(Path(__file__).parent)

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.35
    )

    with mp_vision.FaceDetector.create_from_options(options) as detector:
        # Convert BGR→RGB for MediaPipe
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        for det in result.detections:
            bb = det.bounding_box
            x1 = bb.origin_x
            y1 = bb.origin_y
            x2 = x1 + bb.width
            y2 = y1 + bb.height
            # Small 10% padding
            x1e, y1e, x2e, y2e = expand_box(x1, y1, x2, y2, 0.10, w, h)
            face_boxes.append([x1e, y1e, x2e, y2e])

    face_boxes = nms_boxes(face_boxes, 0.3)
    print(f"  MediaPipe faces: {len(face_boxes)}")
    return face_boxes


# ═════════════════════════════════════════════════════════════
# FACE DETECTION — Layer 2: OpenCV DNN SSD
# ═════════════════════════════════════════════════════════════

def detect_faces_dnn(img):
    """OpenCV DNN SSD face detector — multi-scale."""
    print("\n[2/4] OpenCV DNN face detection...")
    h, w = img.shape[:2]

    proto = Path(__file__).parent / "deploy.prototxt"
    model = Path(__file__).parent / "face_model.caffemodel"

    if not proto.exists():
        print("  Downloading DNN model...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/master/"
            "samples/dnn/face_detector/deploy.prototxt", str(proto))
    if not model.exists():
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_3rdparty/raw/"
            "dnn_samples_face_detector_20170830/"
            "res10_300x300_ssd_iter_140000.caffemodel", str(model))

    net = cv2.dnn.readNetFromCaffe(str(proto), str(model))

    face_boxes = []
    for sz in [300, 500, 700]:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (sz, sz)), 1.0, (sz, sz), (104, 177, 123))
        net.setInput(blob)
        dets = net.forward()
        for i in range(dets.shape[2]):
            conf = dets[0, 0, i, 2]
            if conf < 0.40:
                continue
            b = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            fx1, fy1, fx2, fy2 = b.astype(int)
            if has_skin(img, fx1, fy1, fx2, fy2):
                fx1, fy1, fx2, fy2 = expand_box(fx1, fy1, fx2, fy2, 0.08, w, h)
                face_boxes.append([fx1, fy1, fx2, fy2])

    face_boxes = nms_boxes(face_boxes, 0.3)
    print(f"  DNN faces (skin-validated): {len(face_boxes)}")
    return face_boxes


# ═════════════════════════════════════════════════════════════
# FACE DETECTION — Layer 3: Haar cascades (backup)
# ═════════════════════════════════════════════════════════════

def detect_faces_haar(img):
    """Haar cascade with strict skin validation."""
    print("\n[3/4] Haar cascade face detection...")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    frontal = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    profile = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_profileface.xml')

    face_boxes = []
    for cascade in [frontal, profile]:
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=6,
            minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE)
        for (x, y, fw, fh) in faces:
            if has_skin(img, x, y, x + fw, y + fh, threshold=0.12):
                x1, y1, x2, y2 = expand_box(x, y, x + fw, y + fh, 0.08, w, h)
                face_boxes.append([x1, y1, x2, y2])

    face_boxes = nms_boxes(face_boxes, 0.3)
    print(f"  Haar faces (skin-validated): {len(face_boxes)}")
    return face_boxes


# ═════════════════════════════════════════════════════════════
# TEXT DETECTION — EasyOCR (multi-scale, aggressive)
# ═════════════════════════════════════════════════════════════

def detect_text(img):
    """EasyOCR text detection at multiple preprocessing variants."""
    print("\n[4/6] EasyOCR text detection...")
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    h, w = img.shape[:2]

    text_boxes = []

    # Run on multiple preprocessed variants for better recall
    variants = [
        ("original", img),
        ("contrast", cv2.convertScaleAbs(img, alpha=1.5, beta=20)),
        ("grayscale_eq", None),  # special handling below
    ]

    # Build the equalized grayscale → 3ch variant
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    eq3 = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    variants[2] = ("grayscale_eq", eq3)

    for vname, vimg in variants:
        results = reader.readtext(
            vimg, paragraph=False, min_size=10,
            contrast_ths=0.05, adjust_contrast=0.7,
            text_threshold=0.35, link_threshold=0.3, low_text=0.3,
            width_ths=0.7,
        )

        for det in results:
            if len(det) < 3:
                continue
            bbox, text, conf = det
            if conf < 0.15:
                continue
            if len(text.strip()) < 1:
                continue
            try:
                pts = np.array([[int(p[0]), int(p[1])] for p in bbox])
                x1, y1 = pts[:, 0].min(), pts[:, 1].min()
                x2, y2 = pts[:, 0].max(), pts[:, 1].max()
                pad = max(5, int((x2 - x1) * 0.08))
                text_boxes.append([x1 - pad, y1 - pad, x2 + pad, y2 + pad])
                if vname == "original":
                    print(f"    '{text}' (conf={conf:.2f})")
            except Exception:
                pass

    text_boxes = nms_boxes(text_boxes, 0.4)
    print(f"  Text regions: {len(text_boxes)}")
    return text_boxes


# ═════════════════════════════════════════════════════════════
# LOGO DETECTION — Multi-method (template + colour circles)
# ═════════════════════════════════════════════════════════════

def find_logo_files(image_dir):
    """Auto-detect logo files in the same directory as the image."""
    logo_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    logo_keywords = ['logo', 'lnt', 'l&t', 'larsen', 'brand', 'emblem']
    found = []
    for f in Path(image_dir).iterdir():
        if f.suffix.lower() in logo_exts:
            name_lower = f.stem.lower()
            if any(kw in name_lower for kw in logo_keywords):
                found.append(str(f))
    return found


def detect_logos_template(img, logo_path):
    """Multi-scale, multi-method template matching for logo."""
    print(f"\n[5/6] Logo template matching: {Path(logo_path).name}")
    h, w = img.shape[:2]

    logo_raw = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if logo_raw is None:
        return []

    # Handle transparent PNG
    if logo_raw.shape[2] == 4:
        alpha = logo_raw[:, :, 3:4] / 255.0
        bgr = logo_raw[:, :, :3].astype(float)
        white = np.ones_like(bgr) * 255
        logo_bgr = (bgr * alpha + white * (1 - alpha)).astype(np.uint8)
    else:
        logo_bgr = logo_raw[:, :, :3]

    logo_gray = cv2.cvtColor(logo_bgr, cv2.COLOR_BGR2GRAY)
    lh, lw = logo_gray.shape
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    found = []

    # Method 1: Edge-based template matching
    logo_edges = cv2.Canny(logo_gray, 50, 150)
    work_edges = cv2.Canny(img_gray, 50, 150)

    for scale_frac in np.linspace(0.02, 0.20, 50):
        nw = int(w * scale_frac)
        nh = int(nw * lh / lw)
        if nw < 15 or nh < 15 or nw > w or nh > h:
            continue
        tmpl = cv2.resize(logo_edges, (nw, nh))
        result = cv2.matchTemplate(work_edges, tmpl, cv2.TM_CCOEFF_NORMED)
        locs = np.where(result >= 0.30)
        for col, row in zip(locs[1], locs[0]):
            pad = int(max(nw, nh) * 0.12)
            found.append([col - pad, row - pad, col + nw + pad, row + nh + pad])

    # Method 2: Grayscale template matching (catches different contrast)
    for scale_frac in np.linspace(0.02, 0.20, 50):
        nw = int(w * scale_frac)
        nh = int(nw * lh / lw)
        if nw < 15 or nh < 15 or nw > w or nh > h:
            continue
        tmpl = cv2.resize(logo_gray, (nw, nh))
        result = cv2.matchTemplate(img_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        locs = np.where(result >= 0.45)
        for col, row in zip(locs[1], locs[0]):
            pad = int(max(nw, nh) * 0.12)
            found.append([col - pad, row - pad, col + nw + pad, row + nh + pad])

    # Method 3: Inverted template (logo may appear dark on light, or light on dark)
    logo_inv = cv2.bitwise_not(logo_gray)
    for scale_frac in np.linspace(0.02, 0.20, 30):
        nw = int(w * scale_frac)
        nh = int(nw * lh / lw)
        if nw < 15 or nh < 15 or nw > w or nh > h:
            continue
        tmpl = cv2.resize(logo_inv, (nw, nh))
        result = cv2.matchTemplate(img_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        locs = np.where(result >= 0.45)
        for col, row in zip(locs[1], locs[0]):
            pad = int(max(nw, nh) * 0.12)
            found.append([col - pad, row - pad, col + nw + pad, row + nh + pad])

    unique = nms_boxes(found, 0.3)
    print(f"  Template matches: {len(unique)}")
    return unique


def detect_logos_circles(img):
    """Detect circular logos using Hough Circle Transform.
    The L&T logo is a distinctive dark circle on hi-vis vests."""
    print("\n[6/6] Circular logo detection (Hough)...")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    found = []
    # Look for circles at multiple min/max radii
    for min_r, max_r in [(15, 40), (40, 80), (80, 140)]:
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=min_r * 2,
            param1=100, param2=40,
            minRadius=min_r, maxRadius=max_r
        )
        if circles is not None:
            for c in np.round(circles[0]).astype(int):
                cx, cy, r = c
                # Check if the circle is on a hi-vis vest (yellow/green area)
                # Sample pixels around the circle
                pad_check = int(r * 0.5)
                x1c = max(0, cx - r - pad_check)
                y1c = max(0, cy - r - pad_check)
                x2c = min(w, cx + r + pad_check)
                y2c = min(h, cy + r + pad_check)
                surround = img[y1c:y2c, x1c:x2c]
                if surround.size == 0:
                    continue
                hsv = cv2.cvtColor(surround, cv2.COLOR_BGR2HSV)
                # Hi-vis yellow/green: H=25-75, S>50, V>100
                hiviz = cv2.inRange(hsv, np.array([20, 50, 100]),
                                         np.array([80, 255, 255]))
                hiviz_ratio = np.sum(hiviz > 0) / hiviz.size
                if hiviz_ratio > 0.15:  # Surrounded by hi-vis material
                    pad = int(r * 0.15)
                    found.append([cx - r - pad, cy - r - pad,
                                  cx + r + pad, cy + r + pad])

    unique = nms_boxes(found, 0.3)
    print(f"  Circular logos (on hi-vis): {len(unique)}")
    return unique


# ═════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════════════════════

def process_image(image_path, logo_path=None, output_path=None, debug=False):
    """Full precision pipeline: blur faces, text, and logos."""
    print("=" * 60)
    print("  PRECISION Face, Text & Logo Blur")
    print("  (Faces + text + logos blurred — scene stays sharp)")
    print("=" * 60)

    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not load: {image_path}")
        return

    H_orig, W_orig = image.shape[:2]
    print(f"Input: {image_path} ({W_orig}x{H_orig})")

    # Auto-detect logo files if not provided
    img_dir = str(Path(image_path).parent)
    logo_paths = []
    if logo_path:
        logo_paths = [logo_path]
    else:
        logo_paths = find_logo_files(img_dir)
        if logo_paths:
            print(f"  Auto-detected logo files: {[Path(p).name for p in logo_paths]}")

    # Work at HIGH resolution for accurate detection & strong blur
    TARGET_W = min(4000, W_orig)
    scale = TARGET_W / W_orig
    work = cv2.resize(image, (TARGET_W, int(H_orig * scale)),
                      interpolation=cv2.INTER_CUBIC)
    H, W = work.shape[:2]

    # ── Detect faces from all three detectors ──
    mp_faces = detect_faces_mediapipe(work)
    dnn_faces = detect_faces_dnn(work)
    haar_faces = detect_faces_haar(work)

    all_faces = mp_faces + dnn_faces + haar_faces
    merged_faces = nms_boxes(all_faces, iou_thresh=0.3)

    # Filter false positives by aspect ratio and position
    valid_faces = []
    for bx in merged_faces:
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        ar = bw / max(bh, 1)
        cy = (bx[1] + bx[3]) / 2
        if 0.4 <= ar <= 2.5 and cy < H * 0.80:
            valid_faces.append(bx)
        else:
            print(f"  [filtered] box {bx} — ar={ar:.2f}, cy/H={cy/H:.2f}")
    merged_faces = valid_faces
    print(f"\n  >> Total unique face regions: {len(merged_faces)}")

    # ── Detect text ──
    text_boxes = detect_text(work)

    # ── Detect logos (template matching for each logo file) ──
    logo_boxes = []
    for lp in logo_paths:
        logo_boxes += detect_logos_template(work, lp)

    # ── Detect circular logos on hi-vis vests ──
    circle_logos = detect_logos_circles(work)
    logo_boxes += circle_logos

    logo_boxes = nms_boxes(logo_boxes, 0.3)
    print(f"\n  >> Total logo regions: {len(logo_boxes)}")

    # ═══ DEBUG overlay ═══
    if debug:
        dbg = work.copy()
        for bx in merged_faces:
            cv2.rectangle(dbg, (bx[0], bx[1]), (bx[2], bx[3]), (0, 0, 255), 3)
            cv2.putText(dbg, "FACE", (bx[0], bx[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        for bx in text_boxes:
            cv2.rectangle(dbg, (bx[0], bx[1]), (bx[2], bx[3]), (255, 0, 0), 3)
            cv2.putText(dbg, "TEXT", (bx[0], bx[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        for bx in logo_boxes:
            cv2.rectangle(dbg, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 0), 3)
            cv2.putText(dbg, "LOGO", (bx[0], bx[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        stem = Path(image_path).stem
        dbg_path = str(Path(image_path).parent / f"{stem}_debug.jpg")
        dbg_out = cv2.resize(dbg, (W_orig, H_orig), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(dbg_path, dbg_out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"\n  Debug overlay saved: {dbg_path}")

    # ═══ APPLY BLURS ═══
    print("\n" + "─" * 40)
    print("Applying precision blurs...")

    # Face blur: pixelation + Gaussian, elliptical mask
    for bx in merged_faces:
        blur_face(work, bx[0], bx[1], bx[2], bx[3])

    # Text blur: heavy rectangular
    for bx in text_boxes:
        blur_rect(work, bx[0], bx[1], bx[2], bx[3])

    # Logo blur: heavy rectangular
    for bx in logo_boxes:
        blur_rect(work, bx[0], bx[1], bx[2], bx[3])

    # ── Save ──
    final = cv2.resize(work, (W_orig, H_orig), interpolation=cv2.INTER_LANCZOS4)

    if not output_path:
        stem = Path(image_path).stem
        output_path = str(Path(image_path).parent / f"{stem}_blurred.jpg")

    cv2.imwrite(output_path, final, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\n{'=' * 60}")
    print(f"  ✅ DONE — {output_path}")
    print(f"  Face regions : {len(merged_faces)}")
    print(f"  Text regions : {len(text_boxes)}")
    print(f"  Logo regions : {len(logo_boxes)}")
    print(f"{'=' * 60}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precision Face, Text & Logo Blur")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--logo", help="Path to logo template (PNG)", default=None)
    parser.add_argument("--output", "-o", help="Output path", default=None)
    parser.add_argument("--debug", action="store_true",
                        help="Save debug image showing detection boxes")
    args = parser.parse_args()

    process_image(args.image, args.logo, args.output, args.debug)
