#!/usr/bin/env python3
"""
Face & Text Blur Web App — Flask Backend
Wraps precision_blur.py into a web UI with upload + download.
"""

import os
import uuid
import json
import time
import threading
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory

# ── Import the blur pipeline ──────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

app = Flask(__name__, static_folder="static")

UPLOAD_DIR = Path(__file__).parent / "uploads"
OUTPUT_DIR = Path(__file__).parent / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Job status store: {job_id: {status, progress, result, error}}
jobs = {}

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def run_blur_job(job_id, image_path, output_path, blur_faces, blur_text, blur_logos):
    """Run the blur pipeline in a background thread."""
    try:
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["progress"] = 5

        import cv2
        import numpy as np

        # Import pipeline pieces from precision_blur
        from precision_blur import (
            blur_face, blur_rect, nms_boxes, expand_box,
            has_skin, detect_text, detect_logos_circles
        )

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        H_orig, W_orig = image.shape[:2]

        # Work at high resolution
        TARGET_W = min(3000, W_orig)
        scale = TARGET_W / W_orig
        work = cv2.resize(image, (TARGET_W, int(H_orig * scale)),
                          interpolation=cv2.INTER_CUBIC)
        H, W = work.shape[:2]

        face_count = 0
        text_count = 0
        logo_count = 0

        # ── Face detection ──────────────────────────────────────
        if blur_faces:
            jobs[job_id]["progress"] = 15
            jobs[job_id]["stage"] = "Detecting faces (MediaPipe)..."

            from precision_blur import detect_faces_mediapipe, detect_faces_dnn, detect_faces_haar
            mp_faces  = detect_faces_mediapipe(work)
            jobs[job_id]["progress"] = 30
            jobs[job_id]["stage"] = "Detecting faces (DNN)..."
            dnn_faces  = detect_faces_dnn(work)
            jobs[job_id]["progress"] = 45
            jobs[job_id]["stage"] = "Detecting faces (Haar)..."
            haar_faces = detect_faces_haar(work)

            all_faces = mp_faces + dnn_faces + haar_faces
            merged_faces = nms_boxes(all_faces, iou_thresh=0.3)

            # Filter by aspect ratio / position
            valid_faces = []
            for bx in merged_faces:
                bw, bh = bx[2] - bx[0], bx[3] - bx[1]
                ar = bw / max(bh, 1)
                cy = (bx[1] + bx[3]) / 2
                if 0.4 <= ar <= 2.5 and cy < H * 0.85:
                    valid_faces.append(bx)
            merged_faces = valid_faces

            for bx in merged_faces:
                blur_face(work, bx[0], bx[1], bx[2], bx[3])
            face_count = len(merged_faces)

        # ── Text detection ──────────────────────────────────────
        if blur_text:
            jobs[job_id]["progress"] = 60
            jobs[job_id]["stage"] = "Detecting text (EasyOCR)..."
            text_boxes = detect_text(work)
            for bx in text_boxes:
                blur_rect(work, bx[0], bx[1], bx[2], bx[3])
            text_count = len(text_boxes)

        # ── Logo detection ──────────────────────────────────────
        if blur_logos:
            jobs[job_id]["progress"] = 85
            jobs[job_id]["stage"] = "Detecting logos..."
            circle_logos = detect_logos_circles(work)
            logo_boxes = nms_boxes(circle_logos, 0.3)
            for bx in logo_boxes:
                blur_rect(work, bx[0], bx[1], bx[2], bx[3])
            logo_count = len(logo_boxes)

        # ── Save output ─────────────────────────────────────────
        jobs[job_id]["progress"] = 95
        jobs[job_id]["stage"] = "Saving output..."
        final = cv2.resize(work, (W_orig, H_orig), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(output_path), final, [cv2.IMWRITE_JPEG_QUALITY, 95])

        jobs[job_id]["status"]    = "done"
        jobs[job_id]["progress"]  = 100
        jobs[job_id]["stage"]     = "Complete"
        jobs[job_id]["face_count"] = face_count
        jobs[job_id]["text_count"] = text_count
        jobs[job_id]["logo_count"] = logo_count
        jobs[job_id]["result"]    = output_path.name

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"]  = str(e)
        import traceback
        traceback.print_exc()


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, WEBP"}), 400

    blur_faces = request.form.get("blur_faces", "true").lower() == "true"
    blur_text  = request.form.get("blur_text",  "true").lower() == "true"
    blur_logos = request.form.get("blur_logos", "true").lower() == "true"

    job_id   = str(uuid.uuid4())
    ext      = Path(file.filename).suffix.lower()
    in_path  = UPLOAD_DIR / f"{job_id}_input{ext}"
    out_path = OUTPUT_DIR / f"{job_id}_blurred.jpg"

    file.save(str(in_path))

    jobs[job_id] = {
        "status":    "queued",
        "progress":  0,
        "stage":     "Queued...",
        "result":    None,
        "error":     None,
        "input_file": in_path.name,
    }

    thread = threading.Thread(
        target=run_blur_job,
        args=(job_id, in_path, out_path, blur_faces, blur_text, blur_logos),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/download/<job_id>")
def download(job_id):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Not ready"}), 404
    out_path = OUTPUT_DIR / job["result"]
    return send_file(str(out_path), as_attachment=True, download_name=job["result"])


@app.route("/preview/input/<job_id>")
def preview_input(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    in_path = UPLOAD_DIR / job["input_file"]
    return send_file(str(in_path))


@app.route("/preview/output/<job_id>")
def preview_output(job_id):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Not ready"}), 404
    out_path = OUTPUT_DIR / job["result"]
    return send_file(str(out_path))


if __name__ == "__main__":
    print("=" * 55)
    print("  🔵 HECA Face & Text Blur — Web App")
    print("  Open: http://localhost:5050")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5050, debug=False)
