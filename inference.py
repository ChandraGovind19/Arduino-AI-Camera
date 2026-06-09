"""
inference.py — Face Detection + Age/Gender Estimation
Uses YOLOv11n-face for detection and InsightFace buffalo_l for age/gender.
Runs in a background thread, pulls frames from the camera RTSP stream.
"""

import os

# ── Must be set before ultralytics import ────────────────────────────────────
os.environ["YOLO_CONFIG_DIR"] = os.path.expanduser("~/camera-project/.yolo_config")
os.makedirs(os.path.expanduser("~/camera-project/.yolo_config"), exist_ok=True)

import cv2
import threading
import time
import queue
import json
from datetime import datetime

import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis

# ── Model paths ───────────────────────────────────────────────────────────────
MODELS_DIR      = os.path.join(os.path.dirname(__file__), "models")
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "yolov11n-face.pt")

# ── Tuning constants ──────────────────────────────────────────────────────────
FACE_CONF_THRESHOLD = 0.5   # YOLO detection confidence threshold
INFERENCE_INTERVAL  = 2.0   # seconds between processed frames


def _log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] [Inference] {msg}")


# ── Age helpers ───────────────────────────────────────────────────────────────

def _age_bucket(age: int) -> str:
    """Convert raw age integer from InsightFace to a readable range string."""
    if age <= 2:  return "Child (0-2)"
    if age <= 6:  return "Child (4-6)"
    if age <= 12: return "Child (8-12)"
    if age <= 20: return "Teen (15-20)"
    if age <= 32: return "Adult (25-32)"
    if age <= 43: return "Adult (38-43)"
    if age <= 53: return "Middle-aged (48-53)"
    return "Senior (60+)"


def _age_group(age: int) -> str:
    """Simplified group label from raw age integer."""
    if age <= 12: return "Child"
    if age <= 20: return "Teen"
    if age <= 43: return "Adult"
    if age <= 53: return "Middle-aged"
    return "Senior"


# ─────────────────────────────────────────────────────────────────────────────
#  Inference engine
# ─────────────────────────────────────────────────────────────────────────────

class FaceInferenceEngine:
    """
    Loads models once, exposes process_frame() for single-frame inference.
    YOLOv11n-face handles detection.
    InsightFace buffalo_l handles age + gender on the full frame.
    """

    def __init__(self) -> None:
        _log("Loading YOLOv11n-face detector...")
        self.yolo = YOLO(YOLO_MODEL_PATH)
        _log("YOLOv11n-face loaded.")

        _log("Loading InsightFace buffalo_l...")
        self.insight = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        # Use a slightly larger det_size for better accuracy on real frames
        self.insight.prepare(ctx_id=-1, det_size=(640, 640))
        _log("InsightFace buffalo_l loaded.")

    def process_frame(self, frame: np.ndarray) -> list:
        """
        Run face detection + age/gender on a single BGR frame.

        Strategy:
        - YOLO finds face bounding boxes (better at angles/partial faces)
        - InsightFace runs on the full frame to get age/gender attributes
        - We match InsightFace results to YOLO boxes by bbox overlap
        - Falls back to InsightFace detection alone if no YOLO/InsightFace overlap

        Returns a list of dicts, one per detected face.
        """
        results     = []
        h, w        = frame.shape[:2]

        # ── Step 1: YOLO face detection ───────────────────────────────────────
        yolo_results = self.yolo(frame, conf=FACE_CONF_THRESHOLD, verbose=False)
        yolo_boxes   = []

        if yolo_results and len(yolo_results[0].boxes) > 0:
            for box in yolo_results[0].boxes:
                conf = float(box.conf[0])
                if conf < FACE_CONF_THRESHOLD:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 >= 20 and y2 - y1 >= 20:
                    yolo_boxes.append((x1, y1, x2, y2, conf))

        if not yolo_boxes:
            return results

        # ── Step 2: InsightFace on full frame for age/gender ──────────────────
        # buffalo_l runs its own detection + attribute estimation on the full
        # frame, giving it full context for accurate age/gender prediction
        insight_faces = self.insight.get(frame)

        # Build a lookup: for each InsightFace result store age/gender
        # keyed by its bbox so we can match to YOLO detections
        insight_attrs = []
        for f in insight_faces:
            raw_age    = getattr(f, "age",  None)
            raw_sex    = getattr(f, "sex",  None)   # 'M' or 'F'
            raw_gender = getattr(f, "gender", None) # 0 or 1 (backup)
            ib         = f.bbox.astype(int).tolist() if hasattr(f, "bbox") else None
            insight_attrs.append({
                "bbox":   ib,
                "age":    int(raw_age)    if raw_age    is not None else None,
                "sex":    str(raw_sex)    if raw_sex    is not None else None,
                "gender": int(raw_gender) if raw_gender is not None else None,
            })

        # ── Step 3: Match YOLO boxes to InsightFace results ───────────────────
        for face_id, (x1, y1, x2, y2, conf) in enumerate(yolo_boxes):
            gender      = "Unknown"
            gender_conf = round(conf * 100, 1)
            age_raw     = None

            # Find best matching InsightFace result by IoU
            best_iou  = 0.0
            best_attr = None
            for attr in insight_attrs:
                if attr["bbox"] is None:
                    continue
                iou = _bbox_iou(
                    (x1, y1, x2, y2),
                    (attr["bbox"][0], attr["bbox"][1],
                     attr["bbox"][2], attr["bbox"][3])
                )
                if iou > best_iou:
                    best_iou  = iou
                    best_attr = attr

            # Accept match if reasonable overlap, or use first result if only
            # one face in scene (common case)
            if best_attr is None and len(insight_attrs) == 1:
                best_attr = insight_attrs[0]
                best_iou  = 0.5  # assume match for single face

            if best_attr and best_iou > 0.2:
                # Prefer 'sex' string ('M'/'F'), fall back to 'gender' int
                if best_attr["sex"] is not None:
                    gender = "Male" if best_attr["sex"] == "M" else "Female"
                elif best_attr["gender"] is not None:
                    gender = "Male" if best_attr["gender"] == 1 else "Female"
                age_raw = best_attr["age"]

            # If InsightFace found no match at all, try running on the crop
            if age_raw is None:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_up = cv2.resize(crop, (112, 112))
                    crop_faces = self.insight.get(crop_up)
                    if crop_faces:
                        cf = crop_faces[0]
                        raw_age = getattr(cf, "age", None)
                        raw_sex = getattr(cf, "sex", None)
                        if raw_age    is not None: age_raw = int(raw_age)
                        if raw_sex    is not None:
                            gender = "Male" if raw_sex == "M" else "Female"

            bucket = _age_bucket(age_raw) if age_raw is not None else "Unknown"
            group  = _age_group(age_raw)  if age_raw is not None else "Unknown"

            results.append({
                "face_id":     int(face_id),
                "gender":      gender,
                "gender_conf": gender_conf,
                "age_bucket":  bucket,
                "age_group":   group,
                "age_conf":    gender_conf,
                "bbox":        [int(x1), int(y1), int(x2), int(y2)],
            })

        return results


def _bbox_iou(a: tuple, b: tuple) -> float:
    """Compute Intersection over Union for two bboxes (x1,y1,x2,y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


# ─────────────────────────────────────────────────────────────────────────────
#  Background inference manager
# ─────────────────────────────────────────────────────────────────────────────

class InferenceManager:
    """
    Pulls frames from an RTSP stream in a background thread and runs
    FaceInferenceEngine on them every INFERENCE_INTERVAL seconds.
    Results are pushed to result_queue for Flask SSE to consume.
    """

    def __init__(self) -> None:
        self.engine       = None
        self._thread      = None
        self._stop        = threading.Event()
        self._running     = False
        self.result_queue = queue.Queue(maxsize=50)
        self.rtsp_url     = ""
        self._last_error  = ""

    def start(self, rtsp_url: str) -> None:
        if self._running:
            self.stop()
        self.rtsp_url = rtsp_url
        self._stop.clear()
        self._running = True

        # Lazy load models on first use — stays loaded for session
        if self.engine is None:
            _log("First run — loading models (this takes ~15s)...")
            self.engine = FaceInferenceEngine()

        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="InferenceThread"
        )
        self._thread.start()
        _log(f"Inference started on {rtsp_url}")

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        self._running = False
        _log("Inference stopped.")

    def is_running(self) -> bool:
        return self._running

    def _push(self, msg_type: str, data: dict) -> None:
        """Validate JSON serialisability then push to queue."""
        try:
            json.dumps(data)
        except (TypeError, ValueError) as e:
            _log(f"Push skipped — not serialisable: {e}", "ERROR")
            return
        payload = {
            "type": msg_type,
            "data": data,
            "ts":   datetime.now().strftime("%H:%M:%S"),
        }
        if self.result_queue.full():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                pass
        self.result_queue.put_nowait(payload)

    def _loop(self) -> None:
        _log(f"Opening RTSP stream: {self.rtsp_url}")
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            self._last_error = "Failed to open RTSP stream."
            _log(self._last_error, "ERROR")
            self._running = False
            return

        last_inference = 0.0

        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    _log("Frame read failed — retrying...", "WARN")
                    time.sleep(1)
                    cap.release()
                    cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    continue

                now = time.time()
                if now - last_inference < INFERENCE_INTERVAL:
                    continue

                last_inference = now

                try:
                    faces = self.engine.process_frame(frame)
                except Exception as exc:
                    _log(f"Inference error: {exc}", "ERROR")
                    continue

                if faces:
                    for face in faces:
                        self._push("face", face)
                        _log(
                            f"Face: {face['gender']} ({face['gender_conf']}%) "
                            f"· {face['age_group']} / {face['age_bucket']}"
                        )
                else:
                    self._push("no_face", {"message": "No face detected"})

        finally:
            cap.release()
            self._running = False
            _log("Stream closed.")

            