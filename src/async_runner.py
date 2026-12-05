# -*- coding: utf-8 -*-
"""
Smart Crop Protection live runner for Jetson Nano.

Features:
- 1280x720 MJPEG camera request at 30 FPS (falls back to camera defaults).
- TensorRT detection uses existing 640x640 engines and letterbox preprocessing.
- Independent camera, AI, render and HTTP server threads.
- Each captured frame is processed at most once by the AI thread.
- Three distinct AI-frame confirmations before an event is created.
- Duplicate-event suppression for short ID switches / tracker fragmentation.
- Continuous MJPEG live stream; no continuous video recording.
- Event snapshots are transient RAM data only; never written to disk.
- Compact event metadata CSV for later behaviour-pattern analysis.
- APIs: /stream.mjpg, /api/status, /api/events, /api/events/<id>/snapshot.jpg,
  /api/analytics/patterns and /api/analytics/risk?zone=grid_r2c2
- Wild boar accuracy (v2): per-class thresholds (wild_boar 0.18), tracks and
  confirmation survive boar<->nilgai label flicker, low-light enhancement of
  dark frames for the wildlife engine, and only confident, large-enough person
  boxes suppress an animal. Settings: --boar-conf, --no-enhance-dark,
  --dark-threshold. Reported in /api/status -> "wildlife_detection".

Python 3.6 compatible.
"""
import os
import time
import csv
import json
import argparse
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs

import cv2

import src.trt_detector as trt_detector
from src.trt_detector import Model, Tracker, NAMES, person_overlap
from src.behavior_engine import BehaviorEngine
from src.deterrent_controller import DeterrentController
from src.alert_manager import AlertManager


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "outputs")

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
EVENT_MIN_CONF = 0.20
# Per-class minimum track score for counting a confirmation hit. Wild boar are
# dark, low and mostly nocturnal, so the model often scores them lower.
CLASS_EVENT_MIN_CONF = {"nilgai": 0.20, "wild_boar": 0.18}
# Only reasonably confident person boxes may suppress an overlapping animal.
PERSON_SUPPRESS_CONF = 0.35
CONFIRM_HITS = 3
# Weak-only tracks are already held back by the tracker until they have been
# matched in 3 frames (Tracker.tentative_hits), so in total a weak wild boar
# needs about 5 consistent frames. Raise CONFIRM_HITS_WEAK to be stricter.
STRONG_SCORE = 0.25
CONFIRM_HITS_WEAK = CONFIRM_HITS
CONFIRM_WINDOW_SECONDS = 3.0
TRACK_STATE_TTL = 8.0
EVENT_DEDUPE_SECONDS = 8.0
EVENT_DEDUPE_DISTANCE = 0.045
MAX_MEMORY_EVENTS = 10
JPEG_QUALITY = 90
STREAM_FPS = 25.0
METADATA_FILE = "detection_events.csv"


class State(object):
    lock = threading.Lock()
    event_lock = threading.Lock()
    raw = None
    raw_seq = 0
    raw_time = 0.0
    view_jpeg = None
    view_seq = 0
    detections = []
    events = []
    event_images = {}
    next_event_id = 1
    running = False
    camera_fps = 0.0
    ai_fps = 0.0
    last_error = None
    camera_width = 0
    camera_height = 0
    started_at = 0.0
    last_detection_at = 0.0
    total_captured = 0
    total_inferences = 0
    metadata_path = None
    output_dir = None
    session_id = None
    behavior = None
    alerts = None
    deterrent = None
    wild_model = None
    model_status = {
        "wildlife": {"loaded": False, "error": None},
        "person": {"loaded": False, "error": None},
        "pest": {"loaded": False, "error": None}
    }


def _zone_for_box(box, frame_width, frame_height):
    """Camera-image grid zone; map grid cells to real farm zones during setup."""
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    col = min(3, max(1, int((cx / max(1.0, frame_width)) * 3.0) + 1))
    row = min(3, max(1, int((cy / max(1.0, frame_height)) * 3.0) + 1))
    return "grid_r{}c{}".format(row, col), cx / max(1.0, frame_width), cy / max(1.0, frame_height)


def _metadata_header(writer):
    writer.writerow([
        "event_id", "session_id", "timestamp", "animal", "tracking_id",
        "confidence", "zone", "center_x_norm", "center_y_norm",
        "hour", "weekday", "month"
    ])


def _load_recent_events(path, limit=10000):
    rows = []
    if not os.path.isfile(path):
        return rows
    try:
        with open(path, "r") as source:
            reader = csv.DictReader(source)
            for row in reader:
                rows.append(row)
                if len(rows) > limit:
                    rows.pop(0)
    except Exception as error:
        print("[WARN] Could not read old event metadata: {}".format(error),
              flush=True)
    return rows


def _same_recent_event(animal, zone, center_x, center_y, now_epoch):
    """Suppress near-identical repeat events caused by a short tracking-ID swap."""
    with State.event_lock:
        for old in reversed(State.events):
            if old.get("animal") != animal:
                continue
            if old.get("zone") != zone:
                continue
            old_epoch = float(old.get("_epoch", 0.0))
            if now_epoch - old_epoch > EVENT_DEDUPE_SECONDS:
                continue
            dx = center_x - float(old.get("center_x_norm", 0.0))
            dy = center_y - float(old.get("center_y_norm", 0.0))
            if (dx * dx + dy * dy) ** 0.5 <= EVENT_DEDUPE_DISTANCE:
                return True
    return False


def add_event(session_id, animal, track_id, confidence,
              frame, box, frame_width, frame_height):
    """Create an event with a RAM-only JPEG and append metadata only."""
    zone, center_x, center_y = _zone_for_box(
        box, frame_width, frame_height
    )
    now_dt = datetime.now().astimezone()
    now_epoch = time.time()

    if _same_recent_event(animal, zone, center_x, center_y, now_epoch):
        print("[DUPLICATE SUPPRESSED] {} near previous event in {}".format(
            animal, zone
        ), flush=True)
        return False

    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise IOError("Could not encode event snapshot")

    with State.event_lock:
        event_id = State.next_event_id
        State.next_event_id += 1
        event = {
            "event_id": event_id,
            "session_id": session_id,
            "timestamp": now_dt.isoformat(),
            "animal": animal,
            "tracking_id": int(track_id),
            "confidence": round(float(confidence), 4),
            "zone": zone,
            "center_x_norm": round(center_x, 5),
            "center_y_norm": round(center_y, 5),
            "hour": now_dt.hour,
            "weekday": now_dt.strftime("%A"),
            "month": now_dt.month,
            "snapshot_url": "/api/events/{}/snapshot.jpg".format(event_id),
            "_epoch": now_epoch
        }
        State.events.append(event)
        State.event_images[event_id] = encoded.tobytes()
        if State.behavior is not None:
            try:
                State.behavior.record_sighting(event)
            except Exception as behavior_error:
                print("[BEHAVIOR ERROR] {}".format(behavior_error), flush=True)

        while len(State.events) > MAX_MEMORY_EVENTS:
            old = State.events.pop(0)
            State.event_images.pop(old["event_id"], None)

        metadata_path = State.metadata_path
        if metadata_path:
            new_file = (not os.path.exists(metadata_path) or
                        os.path.getsize(metadata_path) == 0)
            with open(metadata_path, "a") as output:
                writer = csv.writer(output)
                if new_file:
                    _metadata_header(writer)
                writer.writerow([
                    event_id, session_id, now_dt.isoformat(), animal,
                    int(track_id), round(float(confidence), 4), zone,
                    round(center_x, 5), round(center_y, 5),
                    now_dt.hour, now_dt.strftime("%A"), now_dt.month
                ])
                output.flush()

    State.last_detection_at = now_epoch
    print("[NEW SIGHTING] {} | track {} | {} | confidence {:.2f}".format(
        animal, track_id, zone, confidence
    ), flush=True)

    # Alerts are independent of the deterrent and run only for accepted events.
    if State.alerts is not None:
        try:
            State.alerts.notify(animal, track_id)
        except Exception as alert_error:
            print("[ALERT ERROR] {}".format(alert_error), flush=True)

    return True


def _public_event(event):
    return dict((key, value) for key, value in event.items()
                if not key.startswith("_"))


def _read_all_metadata():
    path = State.metadata_path
    if not path or not os.path.isfile(path):
        return []
    return _load_recent_events(path, 10000)


def _analytics_summary():
    rows = _read_all_metadata()
    by_hour = {}
    by_weekday = {}
    by_month = {}
    by_zone = {}
    by_animal = {}
    for row in rows:
        try:
            hour = str(int(row.get("hour", -1)))
            month = str(int(row.get("month", -1)))
            weekday = row.get("weekday", "unknown") or "unknown"
            zone = row.get("zone", "unknown") or "unknown"
            animal = row.get("animal", "unknown") or "unknown"
            by_hour[hour] = by_hour.get(hour, 0) + 1
            by_weekday[weekday] = by_weekday.get(weekday, 0) + 1
            by_month[month] = by_month.get(month, 0) + 1
            by_zone[zone] = by_zone.get(zone, 0) + 1
            by_animal[animal] = by_animal.get(animal, 0) + 1
        except (TypeError, ValueError):
            continue

    now = time.time()
    uptime = max(0.0, now - State.started_at) if State.started_at else 0.0
    last_seen = State.last_detection_at
    no_detection = max(0.0, now - last_seen) if last_seen else uptime

    return {
        "total_recorded_sightings": len(rows),
        "by_hour": by_hour,
        "by_weekday": by_weekday,
        "by_month": by_month,
        "by_zone": by_zone,
        "by_animal": by_animal,
        "camera_uptime_seconds_this_session": int(uptime),
        "seconds_since_last_detection": int(no_detection),
        "note": (
            "Zones are image-grid cells, not surveyed farm locations. "
            "Weather is not included because no verified weather source "
            "has been configured."
        )
    }


def _risk_summary(zone=None):
    """
    Return a transparent historical activity index, not a calibrated
    probability. Requires enough historical records to be meaningful.
    """
    rows = _read_all_metadata()
    if not rows:
        return {
            "risk_index": None,
            "level": "insufficient_data",
            "sample_count": 0,
            "meaning": "No historical sightings are available yet."
        }

    current_hour = datetime.now().hour
    current_weekday = datetime.now().strftime("%A")
    matching = []
    for row in rows:
        try:
            if int(row.get("hour", -1)) != current_hour:
                continue
            if row.get("weekday") != current_weekday:
                continue
            if zone and row.get("zone") != zone:
                continue
            matching.append(row)
        except (TypeError, ValueError):
            continue

    all_count = len(rows)
    matching_count = len(matching)
    # Smoothed frequency index in [0,100]. It is a relative activity signal,
    # not the chance of an animal appearing.
    index = 100.0 * (matching_count + 1.0) / (all_count + 24.0)
    if matching_count < 3:
        level = "insufficient_data"
    elif index >= 20:
        level = "higher_historical_activity"
    elif index >= 8:
        level = "moderate_historical_activity"
    else:
        level = "lower_historical_activity"

    return {
        "risk_index": round(min(100.0, index), 1),
        "level": level,
        "sample_count": matching_count,
        "total_sample_count": all_count,
        "hour": current_hour,
        "weekday": current_weekday,
        "zone": zone or "all_zones",
        "is_probability": False,
        "meaning": (
            "Historical sighting frequency for this hour and weekday. "
            "It is not a calibrated probability or a substitute for live detection."
        )
    }


class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/stream.mjpg"):
            self.stream_video()
        elif path == "/api/status":
            self.send_json(self.status_payload())
        elif path == "/api/events":
            with State.event_lock:
                events = [_public_event(item) for item in State.events]
            self.send_json({"events": events})
        elif path.startswith("/api/events/") and path.endswith("/snapshot.jpg"):
            self.send_snapshot(path)
        elif path == "/api/analytics/patterns":
            query = parse_qs(parsed.query)
            try:
                days = int(query.get("days", ["90"])[0])
                if days < 1 or days > 3650:
                    raise ValueError("days must be between 1 and 3650")
            except (TypeError, ValueError) as error:
                self.send_json({"error": str(error)}, status=400)
                return
            self.send_json(State.behavior.patterns(days) if State.behavior
                           else {"error": "behaviour database unavailable"})
        elif path == "/api/analytics/risk":
            query = parse_qs(parsed.query)
            zone = query.get("zone", [None])[0]
            species = query.get("species", [None])[0]
            try:
                days = int(query.get("days", ["90"])[0])
                if days < 1 or days > 3650:
                    raise ValueError("days must be between 1 and 3650")
            except (TypeError, ValueError) as error:
                self.send_json({"error": str(error)}, status=400)
                return
            self.send_json(State.behavior.risk(zone, species, days)
                           if State.behavior else
                           {"error": "behaviour database unavailable"})
        elif path == "/api/deterrent/status":
            self.send_json(State.deterrent.status() if State.deterrent
                           else {"enabled": False, "status": "unavailable"})
        else:
            self.send_error(404)

    def status_payload(self):
        now = time.time()
        uptime = max(0.0, now - State.started_at) if State.started_at else 0.0
        last_seen = State.last_detection_at
        return {
            "running": State.running,
            "camera_fps": round(State.camera_fps, 2),
            "ai_fps": round(State.ai_fps, 2),
            "camera_resolution": "{}x{}".format(
                State.camera_width, State.camera_height
            ),
            "uptime_seconds": int(uptime),
            "seconds_since_last_detection": int(
                max(0.0, now - last_seen) if last_seen else uptime
            ),
            "captured_frames": State.total_captured,
            "inference_frames": State.total_inferences,
            "last_error": State.last_error,
            "deterrent": (State.deterrent.status()
                          if State.deterrent else {"enabled": False}),
            "wildlife_detection": {
                "classes": list(NAMES),
                "track_start_threshold": dict(
                    (NAMES[k], v) for k, v in trt_detector.TRACK_START_CONF.items()
                    if 0 <= k < len(NAMES)
                ),
                "event_min_threshold": dict(CLASS_EVENT_MIN_CONF),
                "confirm_hits": CONFIRM_HITS,
                "confirm_hits_weak": CONFIRM_HITS_WEAK,
                "person_suppress_threshold": PERSON_SUPPRESS_CONF,
                "low_light_enhancement": bool(trt_detector.ENHANCE_DARK),
                "dark_threshold": trt_detector.DARK_THRESHOLD,
                "enhanced_frames": (State.wild_model.enhanced_frames
                                    if State.wild_model is not None else 0),
                "class_agnostic_nms": True,
                "class_voting": True
            }
        }

    def stream_video(self):
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        interval = 1.0 / STREAM_FPS
        last_sent = None
        try:
            while State.running:
                with State.lock:
                    payload = State.view_jpeg
                    seq = State.view_seq
                if payload is not None and seq != last_sent:
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(payload)).encode("ascii") +
                        b"\r\n\r\n" + payload + b"\r\n"
                    )
                    last_sent = seq
                time.sleep(interval)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def send_snapshot(self, path):
        try:
            event_id = int(path.split("/")[3])
        except (ValueError, IndexError):
            self.send_error(400)
            return

        with State.event_lock:
            payload = State.event_images.get(event_id)
        if payload is None:
            self.send_error(404, "Snapshot expired from RAM")
            return

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def send_json(self, data, status=200):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class ThreadedServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def capture_loop(camera):
    count = 0
    started = time.time()
    while State.running:
        ok, frame = camera.read()
        if not ok or frame is None:
            with State.lock:
                State.last_error = "Camera frame read failed"
            time.sleep(0.05)
            continue

        with State.lock:
            State.raw = frame
            State.raw_seq += 1
            State.raw_time = time.time()
            State.total_captured += 1

        count += 1
        elapsed = time.time() - started
        if elapsed >= 1.0:
            with State.lock:
                State.camera_fps = count / elapsed
            count = 0
            started = time.time()


def ai_loop(wild_model, person_model, session_id):
    tracker = Tracker()
    track_state = {}
    confirmed_ids = set()
    last_processed_seq = -1
    frame_count = 0
    started = time.time()

    while State.running:
        with State.lock:
            seq = State.raw_seq
            frame = None if State.raw is None else State.raw.copy()

        # Critical: confirmation counts only distinct captured frames.
        if frame is None or seq == last_processed_seq:
            time.sleep(0.005)
            continue
        last_processed_seq = seq

        try:
            height, width = frame.shape[:2]
            person_detections = person_model.run(frame, 0.25, True)
            people = [item[0] for item in person_detections
                      if item[1] >= PERSON_SUPPRESS_CONF]

            wildlife = wild_model.run(frame, 0.10, False)
            wildlife = [
                item for item in wildlife
                if 0 <= item[2] < len(NAMES) and
                not person_overlap(item[0], people)
            ]

            tracks = tracker.update(wildlife)
            boxes = []
            active_ids = set()
            now = time.time()
            if wildlife:
                State.last_detection_at = now

            for track in tracks:
                track_id = int(track.id)
                animal = NAMES[track.cls]
                score = float(track.score)
                box = list(track.box)
                boxes.append((box, animal, track_id, score))
                active_ids.add(track_id)

                if (track_id in confirmed_ids or
                        score < CLASS_EVENT_MIN_CONF.get(animal, EVENT_MIN_CONF)):
                    continue

                info = track_state.get(track_id)
                if info is not None and info["animal"] != animal:
                    # The tracker's class vote changed the label (boar<->nilgai
                    # flicker). Keep the confirmation progress; the event uses
                    # the label that is current when it is confirmed.
                    info["animal"] = animal
                if info is None:
                    info = {
                        "animal": animal,
                        "hits": 0,
                        "best_score": -1.0,
                        "best_frame": None,
                        "best_box": None,
                        "first_seen": now,
                        "last_seen": now
                    }
                    track_state[track_id] = info

                info["hits"] += 1
                info["last_seen"] = now
                if score > info["best_score"]:
                    info["best_score"] = score
                    info["best_frame"] = frame.copy()
                    info["best_box"] = box

                required_hits = (CONFIRM_HITS if info["best_score"] >= STRONG_SCORE
                                 else CONFIRM_HITS_WEAK)
                if (info["hits"] >= required_hits and
                        now - info["first_seen"] <= CONFIRM_WINDOW_SECONDS):
                    try:
                        best = info["best_frame"].copy()
                        x1, y1, x2, y2 = [int(v) for v in info["best_box"]]
                        cv2.rectangle(best, (x1, y1), (x2, y2),
                                      (0, 220, 0), 2)
                        cv2.putText(
                            best, "{} ID:{} {:.2f}".format(
                                animal, track_id, info["best_score"]
                            ),
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 220, 0), 2
                        )
                        add_event(
                            session_id, animal, track_id,
                            info["best_score"], best, info["best_box"],
                            width, height
                        )
                        confirmed_ids.add(track_id)
                    except Exception as error:
                        with State.lock:
                            State.last_error = "Event: " + str(error)
                        print("[EVENT ERROR] {}".format(error), flush=True)

            for track_id in list(track_state.keys()):
                info = track_state[track_id]
                if track_id not in active_ids:
                    if now - info["last_seen"] > TRACK_STATE_TTL:
                        del track_state[track_id]
                elif now - info["first_seen"] > CONFIRM_WINDOW_SECONDS:
                    # Restart confirmation window if the animal remains visible
                    # but had intermittent confidence during the first window.
                    if info["hits"] < CONFIRM_HITS_WEAK:
                        info["hits"] = 0
                        info["best_score"] = -1.0
                        info["best_frame"] = None
                        info["best_box"] = None
                        info["first_seen"] = now

            if len(confirmed_ids) > 5000:
                # Track IDs are monotonically increasing. Keep recent IDs only.
                confirmed_ids = set(sorted(confirmed_ids)[-2500:])

            frame_count += 1
            elapsed = time.time() - started
            if elapsed >= 1.0:
                with State.lock:
                    State.ai_fps = frame_count / elapsed
                frame_count = 0
                started = time.time()

            with State.lock:
                State.detections = boxes
                State.total_inferences += 1
                State.last_error = None

        except Exception as error:
            with State.lock:
                State.last_error = "AI: " + str(error)
            print("[AI ERROR] {}".format(error), flush=True)
            time.sleep(0.05)


def render_loop():
    while State.running:
        with State.lock:
            frame = None if State.raw is None else State.raw.copy()
            boxes = list(State.detections)
            camera_fps = State.camera_fps
            ai_fps = State.ai_fps
            error = State.last_error
            seq = State.raw_seq

        if frame is None:
            time.sleep(0.01)
            continue

        for box, animal, track_id, score in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                frame, "{} ID:{} {:.2f}".format(animal, track_id, score),
                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 220, 0), 2
            )

        cv2.putText(
            frame, "CAM {:.1f} FPS | AI {:.1f} FPS".format(
                camera_fps, ai_fps
            ),
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 255), 2
        )
        if error:
            cv2.putText(
                frame, error[:90], (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1
            )

        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if ok:
            with State.lock:
                State.view_jpeg = encoded.tobytes()
                State.view_seq = seq
        time.sleep(0.01)


def open_camera(camera_index):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        raise RuntimeError("Camera failed to open; check --camera index")

    # Request MJPEG before setting dimensions and frame rate.
    camera.set(cv2.CAP_PROP_FOURCC,
               cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = camera.get(cv2.CAP_PROP_FPS)
    fourcc_value = int(camera.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([
        chr((fourcc_value >> (8 * index)) & 0xFF)
        for index in range(4)
    ])

    print("[CAMERA] {}x{} | {:.1f} FPS | FOURCC {}".format(
        actual_width, actual_height, actual_fps, fourcc
    ), flush=True)

    if actual_width < 640 or actual_height < 360:
        print("[WARN] Camera negotiated a low resolution.", flush=True)
    return camera, actual_width, actual_height


def main():
    parser = argparse.ArgumentParser(
        description="Smart Crop Protection live TensorRT runner"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output-dir", default=DEFAULT_OUT)
    parser.add_argument("--boar-conf", type=float, default=0.18,
                        help="wild boar threshold to start a track and count a hit (default 0.18)")
    parser.add_argument("--no-enhance-dark", action="store_true",
                        help="disable low-light enhancement for the wildlife engine")
    parser.add_argument("--dark-threshold", type=float, default=60.0,
                        help="mean brightness below which a frame is enhanced (default 60)")
    args = parser.parse_args()

    if not 0.05 <= args.boar_conf <= 0.9:
        parser.error("--boar-conf must be between 0.05 and 0.9")
    trt_detector.TRACK_START_CONF[NAMES.index("wild_boar")] = args.boar_conf
    CLASS_EVENT_MIN_CONF["wild_boar"] = args.boar_conf
    trt_detector.ENHANCE_DARK = not args.no_enhance_dark
    trt_detector.DARK_THRESHOLD = args.dark_threshold

    out_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    metadata_path = os.path.join(out_dir, METADATA_FILE)
    # Verify metadata-only write access.
    test_path = os.path.join(out_dir, ".write_test")
    with open(test_path, "w") as test_file:
        test_file.write("ok")
    os.remove(test_path)

    State.running = False
    State.raw = None
    State.raw_seq = 0
    State.raw_time = 0.0
    State.view_jpeg = None
    State.view_seq = 0
    State.detections = []
    State.events = []
    State.event_images = {}
    State.next_event_id = 1
    State.camera_fps = 0.0
    State.ai_fps = 0.0
    State.last_error = None
    State.total_captured = 0
    State.total_inferences = 0
    State.started_at = time.time()
    State.last_detection_at = 0.0
    State.metadata_path = metadata_path
    State.output_dir = out_dir
    State.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    State.behavior = BehaviorEngine(os.path.join(out_dir, "behavior_history.sqlite3"))
    State.alerts = AlertManager(
        output_dir=out_dir,
        cooldown_seconds=30.0,
        sound_enabled=True
    )
    # Safe default: no relay hardware is energized until the circuit and
    # non-harmful deterrent have been validated on the actual device.
    State.deterrent = DeterrentController(
        enabled=False,
        pin=18,
        active_level=1,
        inactive_level=0,
        duration_seconds=5.0,
        cooldown_seconds=30.0,
        gpio_mode="BOARD"
    )

    print("[START] Output directory (metadata + behaviour database): {}".format(out_dir),
          flush=True)
    print("[START] Loading existing TensorRT engines; no engine rebuild...",
          flush=True)
    wild_engine = os.path.join(ROOT, "models", "sentinel_yolo_v1_real.engine")
    person_engine = os.path.join(ROOT, "models", "yolov8n.engine")
    wild_model = Model(wild_engine)
    person_model = Model(person_engine)
    State.wild_model = wild_model

    camera, width, height = open_camera(args.camera)
    State.camera_width = width
    State.camera_height = height

    server = ThreadedServer(("0.0.0.0", args.port), StreamHandler)
    server_thread = threading.Thread(target=server.serve_forever)
    server_thread.daemon = True
    server_thread.start()

    State.running = True
    threads = [
        threading.Thread(target=capture_loop, args=(camera,)),
        threading.Thread(
            target=ai_loop,
            args=(wild_model, person_model, State.session_id)
        ),
        threading.Thread(target=render_loop)
    ]
    for thread in threads:
        thread.daemon = True
        thread.start()

    print("[READY] LIVE FEED: http://JETSON_IP:{}/stream.mjpg".format(
        args.port
    ), flush=True)
    print("[READY] EVENTS: http://JETSON_IP:{}/api/events".format(
        args.port
    ), flush=True)
    print("[READY] STATUS: http://JETSON_IP:{}/api/status".format(
        args.port
    ), flush=True)
    print("[READY] PATTERNS: http://JETSON_IP:{}/api/analytics/patterns".format(
        args.port
    ), flush=True)
    print("[READY] HISTORICAL ACTIVITY: http://JETSON_IP:{}/api/analytics/risk".format(
        args.port
    ), flush=True)
    print("[READY] DETERRENT STATUS: http://JETSON_IP:{}/api/deterrent/status".format(
        args.port
    ), flush=True)
    print("[RULE] Event confirmation: {} distinct AI frames | min confidence {}".format(
        CONFIRM_HITS, CLASS_EVENT_MIN_CONF
    ), flush=True)
    print("[RULE] Track start thresholds: {} | low-light enhancement: {} (dark < {:.0f})".format(
        dict((NAMES[k], v) for k, v in trt_detector.TRACK_START_CONF.items()),
        "ON" if trt_detector.ENHANCE_DARK else "OFF", trt_detector.DARK_THRESHOLD
    ), flush=True)
    print("[STORAGE] Video recording OFF | Disk snapshots OFF | RAM snapshots ON",
          flush=True)
    print("[STORAGE] Event metadata CSV: {}".format(metadata_path), flush=True)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[STOP] Stopping runner...", flush=True)
    finally:
        State.running = False
        for thread in threads:
            thread.join(timeout=3.0)
        camera.release()
        server.shutdown()
        server.server_close()

        # Always attempt to switch the relay OFF during shutdown.
        if State.deterrent is not None:
            try:
                State.deterrent.cleanup()
            except Exception as cleanup_error:
                print("[DETERRENT CLEANUP ERROR] {}".format(
                    cleanup_error
                ), flush=True)

        with State.event_lock:
            State.event_images.clear()
            State.events = []
        State.alerts = None
        State.behavior = None
        print("[STOP] Stopped. No video or snapshot image files were written.",
              flush=True)


if __name__ == "__main__":
    main()
