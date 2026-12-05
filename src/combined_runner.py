# -*- coding: utf-8 -*-
"""
Combined wildlife + pest runner.
Adds API endpoints without editing async_runner.py or trt_detector.py.
Jetson Nano / Python 3.6 / TensorRT 8.2.
"""
import os
import time
import atexit
import csv
import threading
import json
from datetime import datetime
from urllib.parse import urlparse, parse_qs

from src import async_runner as base
from src.trt_detector import Model, Tracker, NAMES, person_overlap, iou
from src.pest_trt_detector import PestModel, PEST_NAMES
from src.audio_manager import AudioManager
from src.alert_manager import AlertManager

OriginalStreamHandler = base.StreamHandler
ROOT = base.ROOT
AUDIO = AudioManager(
    os.path.join(ROOT, 'audio'),
    device='PulseAudio default sink',
    enabled=True, wait_seconds=3.0, lost_grace_seconds=1.5,
    output_dir=os.path.join(ROOT, 'outputs')
)
WILDLIFE_CONFIDENCE = 0.60
DETERRENT_MIN_CONFIDENCE = 0.70
PERSON_CONFIDENCE = 0.25
PEST_CONFIDENCE = 0.60
PEST_EVERY_N_FRAMES = 3
PEST_EVENT_CONFIRMATIONS = 2
PEST_EVENT_COOLDOWN_SECONDS = 60.0
PEST_MAX_API_EVENTS = 200
PERSON_ABSENCE_SECONDS = 2.0

_PEST_LOCK = threading.Lock()
_PEST_EVENTS = []
_PEST_NEXT_ID = 1
_PEST_PREVIOUS = []
_PEST_COOLDOWNS = {}
_PEST_CSV_PATH = None
_LAST_LIVE_UPDATE = 0.0


def _append_pest_event(session_id, detection, frame_width, frame_height):
    global _PEST_NEXT_ID
    box, confidence, class_id = detection
    pest_name = PEST_NAMES[class_id]
    zone, center_x, center_y = base._zone_for_box(
        box, frame_width, frame_height
    )
    now = time.time()
    cooldown_key = (pest_name, zone)
    with _PEST_LOCK:
        previous = _PEST_COOLDOWNS.get(cooldown_key, 0.0)
        if now - previous < PEST_EVENT_COOLDOWN_SECONDS:
            return
        _PEST_COOLDOWNS[cooldown_key] = now
        event = {
            "event_id": _PEST_NEXT_ID,
            "session_id": session_id,
            "timestamp": datetime.now().astimezone().isoformat(),
            "category": "pest",
            "class_name": pest_name,
            "confidence": round(float(confidence), 4),
            "bbox_xyxy": [round(float(v), 2) for v in box],
            "zone": zone,
            "center_x_norm": round(center_x, 5),
            "center_y_norm": round(center_y, 5),
            "deterrent_triggered": False
        }
        _PEST_NEXT_ID += 1
        _PEST_EVENTS.append(event)
        while len(_PEST_EVENTS) > PEST_MAX_API_EVENTS:
            _PEST_EVENTS.pop(0)

    # Separate pest history file. Never calls wildlife alerts or GPIO deterrent.
    if _PEST_CSV_PATH:
        try:
            new_file = (not os.path.exists(_PEST_CSV_PATH) or
                        os.path.getsize(_PEST_CSV_PATH) == 0)
            with open(_PEST_CSV_PATH, "a") as output:
                writer = csv.writer(output)
                if new_file:
                    writer.writerow([
                        "event_id", "session_id", "timestamp", "class_name",
                        "confidence", "x1", "y1", "x2", "y2", "zone"
                    ])
                writer.writerow([
                    event["event_id"], session_id, event["timestamp"],
                    pest_name, event["confidence"],
                    event["bbox_xyxy"][0], event["bbox_xyxy"][1],
                    event["bbox_xyxy"][2], event["bbox_xyxy"][3], zone
                ])
        except Exception as error:
            print("[PEST CSV ERROR] {}".format(error), flush=True)

    print("[PEST EVENT] {} | {} | confidence {:.2f}".format(
        pest_name, zone, confidence
    ), flush=True)


def _confirm_pest_events(detections, session_id, width, height):
    """Require a same-class box to recur on the next pest inference."""
    global _PEST_PREVIOUS
    current = []
    used_previous = set()

    for detection in detections:
        box, confidence, class_id = detection
        best_index = -1
        best_iou = 0.0
        for index, previous in enumerate(_PEST_PREVIOUS):
            if index in used_previous or previous["class_id"] != class_id:
                continue
            overlap = iou(box, previous["box"])
            if overlap > best_iou:
                best_iou = overlap
                best_index = index

        streak = 1
        if best_index >= 0 and best_iou >= 0.25:
            used_previous.add(best_index)
            streak = _PEST_PREVIOUS[best_index]["streak"] + 1

        current.append({
            "box": box, "confidence": confidence,
            "class_id": class_id, "streak": streak
        })
        if streak >= PEST_EVENT_CONFIRMATIONS:
            _append_pest_event(
                session_id, detection, width, height
            )

    _PEST_PREVIOUS = current


def _live_detections_payload():
    with base.State.lock:
        boxes = list(base.State.detections)
        seq = base.State.raw_seq
        cam_fps = base.State.camera_fps
        ai_fps = base.State.ai_fps
    detections = []
    now_iso = datetime.now().astimezone().isoformat()
    for box, label, track_id, score in boxes:
        is_pest = label in PEST_NAMES
        detections.append({
            "category": "pest" if is_pest else "wildlife",
            "class_name": label,
            "tracking_id": int(track_id) if track_id else None,
            "confidence": round(float(score), 4),
            "bbox_xyxy": [round(float(v), 2) for v in box]
        })
    return {
        "timestamp": now_iso,
        "frame_sequence": seq,
        "camera_fps": round(cam_fps, 2),
        "ai_fps": round(ai_fps, 2),
        "count": len(detections),
        "detections": detections
    }


def _history_limit(query):
    try:
        limit = int(query.get("limit", ["50"])[0])
        if limit < 1 or limit > 500:
            raise ValueError("limit must be between 1 and 500")
        return limit
    except (TypeError, ValueError):
        raise ValueError("limit must be between 1 and 500")


def _read_wildlife_history():
    path = base.State.metadata_path
    if not path or not os.path.isfile(path):
        return []

    events = []
    try:
        with open(path, "r") as source:
            for row in csv.DictReader(source):
                animal = row.get("animal", "").strip()
                timestamp = row.get("timestamp", "").strip()
                if not animal or not timestamp:
                    continue

                snapshot_path = row.get("snapshot_path", "").strip()
                event = {
                    "event_id": row.get("event_id") or None,
                    "session_id": row.get("session_id"),
                    "timestamp": timestamp,
                    "animal": animal,
                    "tracking_id": row.get("tracking_id") or None,
                    "confidence": float(row.get("confidence") or 0),
                    "zone": row.get("zone") or None,
                    "center_x_norm": (
                        float(row["center_x_norm"])
                        if row.get("center_x_norm") else None
                    ),
                    "center_y_norm": (
                        float(row["center_y_norm"])
                        if row.get("center_y_norm") else None
                    ),
                    "category": "wildlife",
                    "source": "history",
                    "snapshot_available": bool(
                        snapshot_path and os.path.isfile(snapshot_path)
                    )
                }
                events.append(event)
    except Exception as error:
        print("[WILDLIFE HISTORY ERROR] {}".format(error), flush=True)

    return events


def _read_pest_history():
    path = _PEST_CSV_PATH
    if not path:
        path = os.path.join(base.ROOT, "outputs", "pest_events.csv")
    if not os.path.isfile(path):
        return []

    events = []
    try:
        with open(path, "r") as source:
            for row in csv.DictReader(source):
                try:
                    box = [
                        float(row["x1"]), float(row["y1"]),
                        float(row["x2"]), float(row["y2"])
                    ]
                    event = {
                        "event_id": int(row["event_id"]),
                        "session_id": row.get("session_id"),
                        "timestamp": row["timestamp"],
                        "category": "pest",
                        "class_name": row["class_name"],
                        "confidence": float(row["confidence"]),
                        "bbox_xyxy": box,
                        "zone": row.get("zone"),
                        "tracking_id": None,
                        "deterrent_triggered": False,
                        "source": "history"
                    }
                    events.append(event)
                except (KeyError, TypeError, ValueError):
                    continue
    except Exception as error:
        print("[PEST HISTORY ERROR] {}".format(error), flush=True)

    return events


def _event_key(event, pest=False):
    if pest:
        return (
            event.get("session_id"),
            event.get("timestamp"),
            event.get("class_name"),
            event.get("confidence"),
            tuple(event.get("bbox_xyxy") or [])
        )
    return (
        event.get("session_id"),
        event.get("timestamp"),
        event.get("animal"),
        event.get("tracking_id"),
        event.get("confidence")
    )


def _merge_event_history(history, live, limit, pest=False):
    merged = {}
    for event in history:
        merged[_event_key(event, pest)] = event
    for event in live:
        item = dict(event)
        item["source"] = "live"
        merged[_event_key(item, pest)] = item

    result = list(merged.values())
    result.sort(
        key=lambda item: item.get("timestamp", ""),
        reverse=True
    )
    return result[:limit]


class CombinedStreamHandler(OriginalStreamHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/detections":
            self.send_json(_live_detections_payload())
            return

        if parsed.path == "/api/events":
            try:
                limit = _history_limit(parse_qs(parsed.query))
            except ValueError as error:
                self.send_json({"error": str(error)}, status=400)
                return

            history = _read_wildlife_history()
            with base.State.event_lock:
                live = [
                    base._public_event(item)
                    for item in base.State.events
                ]
            events = _merge_event_history(history, live, limit)
            self.send_json({
                "count": len(events),
                "events": events,
                "limit": limit
            })
            return
        if parsed.path == "/api/pest/events":
            try:
                limit = _history_limit(parse_qs(parsed.query))
            except ValueError as error:
                self.send_json({"error": str(error)}, status=400)
                return

            history = _read_pest_history()
            with _PEST_LOCK:
                live = list(_PEST_EVENTS)
            events = _merge_event_history(
                history, live, limit, pest=True
            )
            self.send_json({
                "count": len(events),
                "events": events,
                "limit": limit
            })
            return
        if parsed.path == "/api/app/health":
            with base.State.lock:
                running = base.State.running
                error = base.State.last_error
                captured = base.State.total_captured
                inferences = base.State.total_inferences
                models = dict(
                    (name, dict(status))
                    for name, status in base.State.model_status.items()
                )
            with _PEST_LOCK:
                pest_event_count = len(_PEST_EVENTS)
            all_loaded = all(
                models.get(name, {}).get("loaded", False)
                for name in ("wildlife", "person", "pest")
            )
            self.send_json({
                "ok": bool(running and error is None and all_loaded),
                "running": running,
                "last_error": error,
                "captured_frames": captured,
                "inference_frames": inferences,
                "pest_engine": (
                    "loaded" if models.get("pest", {}).get("loaded")
                    else "not_loaded"
                ),
                "models": models,
                "pest_classes": PEST_NAMES,
                "wildlife_classes": NAMES,
                "api_version": "1.0",
                "pest_events_in_memory": pest_event_count
            })
            return
        if parsed.path == "/api/audio/status":
            self.send_json(AUDIO.status())
            return
        OriginalStreamHandler.do_GET(self)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path not in (
            "/api/audio/enable", "/api/audio/play", "/api/audio/stop"
        ):
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 4096:
                self.send_json({"ok": False, "error": "Request too large"}, 413)
                return
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON object required")

            if parsed.path == "/api/audio/enable":
                result = AUDIO.set_enabled(data.get("enabled", False))
                self.send_json({"ok": True, "audio": result})
            elif parsed.path == "/api/audio/play":
                result = AUDIO.play(data.get("animal", ""))
                self.send_json(result, 200 if result.get("ok") else 400)
            else:
                self.send_json({"ok": True, "audio": AUDIO.stop()})
        except Exception as error:
            self.send_json({"ok": False, "error": str(error)}, 400)

    def status_payload(self):
        payload = OriginalStreamHandler.status_payload(self)
        with base.State.lock:
            models = dict(
                (name, dict(status))
                for name, status in base.State.model_status.items()
            )

        for name, classes, threshold in (
            ("wildlife", NAMES, WILDLIFE_CONFIDENCE),
            ("person", ["person"], PERSON_CONFIDENCE),
            ("pest", PEST_NAMES, PEST_CONFIDENCE)
        ):
            status = models.setdefault(
                name, {"loaded": False, "error": "Status unavailable"}
            )
            status["classes"] = classes
            status["confidence_threshold"] = threshold

        payload.update({
            "models": models,
            "pest_inference_interval_frames": PEST_EVERY_N_FRAMES
        })
        return payload


def combined_ai_loop(wild_model, person_model, session_id):
    global _PEST_CSV_PATH, _PEST_PREVIOUS

    with base.State.lock:
        base.State.model_status["wildlife"]["loaded"] = (
            wild_model is not None
        )
        base.State.model_status["wildlife"]["error"] = None

        base.State.model_status["person"]["loaded"] = (
            person_model is not None
        )
        base.State.model_status["person"]["error"] = None

    pest_engine = os.path.join(ROOT, "models", "pest.engine")
    try:
        pest_model = PestModel(pest_engine)
        with base.State.lock:
            base.State.model_status["pest"]["loaded"] = True
            base.State.model_status["pest"]["error"] = None
    except Exception as error:
        message = "Pest model initialization: " + str(error)
        with base.State.lock:
            base.State.model_status["pest"]["loaded"] = False
            base.State.model_status["pest"]["error"] = str(error)
            base.State.last_error = message
        print("[ERROR] " + message, flush=True)
        return

    _PEST_CSV_PATH = os.path.join(base.State.output_dir, "pest_events.csv")
    _PEST_PREVIOUS = []
    alert_manager = AlertManager(
        base.State.output_dir, cooldown_seconds=30.0,
        sound_enabled=False
    )

    tracker = Tracker()
    track_state = {}
    confirmed_ids = set()
    deterrent_triggered_ids = set()
    last_seq = -1
    pest_frame_counter = 0
    pest_boxes = []
    last_person_seen = 0.0
    frame_count = 0
    fps_started = time.time()

    print("[COMBINED] Wildlife + pest detection active", flush=True)

    while base.State.running:
        with base.State.lock:
            seq = base.State.raw_seq
            frame = (None if base.State.raw is None
                     else base.State.raw.copy())

        if frame is None or seq == last_seq:
            time.sleep(0.005)
            continue
        last_seq = seq
        try:
            height, width = frame.shape[:2]

            people_detections = person_model.run(
                frame, PERSON_CONFIDENCE, True
            )
            people = [item[0] for item in people_detections]

            person_check_time = time.time()
            if people:
                last_person_seen = person_check_time

            person_blocking_pests = (
                bool(people) or
                (last_person_seen > 0.0 and
                 person_check_time - last_person_seen <
                 PERSON_ABSENCE_SECONDS)
            )

            wildlife = wild_model.run(
                frame, WILDLIFE_CONFIDENCE, False
            )
            wildlife = [
                item for item in wildlife
                if 0 <= item[2] < len(NAMES) and
                not person_overlap(item[0], people)
            ]

            if person_blocking_pests:
                # Clear stale pest detections and reset event confirmation.
                pest_boxes = []
                _PEST_PREVIOUS = []
            else:
                pest_frame_counter += 1
                if pest_frame_counter % PEST_EVERY_N_FRAMES == 0:
                    pest_detections = pest_model.run(
                        frame, PEST_CONFIDENCE
                    )
                    pest_boxes = [
                        (item[0], PEST_NAMES[item[2]], 0, item[1])
                        for item in pest_detections
                        if 0 <= item[2] < len(PEST_NAMES)
                    ]
                    _confirm_pest_events(
                        pest_detections, session_id, width, height
                    )

            tracks = tracker.update(wildlife)
            boxes = list(pest_boxes)
            active_tracks = {}
            now = time.time()

            for track in tracks:
                track_id = int(track.id)
                animal = NAMES[track.cls]
                score = float(track.score)
                box = list(track.box)
                boxes.append((box, animal, track_id, score))
                if (score >= DETERRENT_MIN_CONFIDENCE and
                        track_id not in deterrent_triggered_ids):
                    # GPIO deterrent, if configured and enabled.
                    if base.State.deterrent is not None:
                        try:
                            base.State.deterrent.activate()
                        except Exception as error:
                            print("[DETERRENT GPIO ERROR] {}".format(error),
                                  flush=True)

                    # Audio is independent of GPIO.
                    if AUDIO.enabled:
                        try:
                            result = AUDIO.start_session(animal, track_id)
                            if not result.get("ok"):
                                print("[AUDIO] {}".format(
                                    result.get("error")), flush=True)
                        except Exception as error:
                            print("[AUDIO ERROR] {}".format(error), flush=True)

                    deterrent_triggered_ids.add(track_id)
                    print("[DETERRENT] {} | confidence {:.2f}".format(
                        animal, score), flush=True)

                # Keep a triggered animal active while its track exists.
                if track_id in deterrent_triggered_ids:
                    active_tracks[track_id] = animal

                if track_id in confirmed_ids:
                    active_tracks[track_id] = animal
                    continue
                if score < base.EVENT_MIN_CONF:
                    continue
                info = track_state.get(track_id)
                if info is None or info["animal"] != animal:
                    info = {
                        "animal": animal, "hits": 0, "best_score": -1.0,
                        "best_frame": None, "best_box": None,
                        "first_seen": now, "last_seen": now
                    }
                    track_state[track_id] = info

                info["hits"] += 1
                info["last_seen"] = now
                if score > info["best_score"]:
                    info["best_score"] = score
                    info["best_frame"] = frame.copy()
                    info["best_box"] = box

                if (info["hits"] >= base.CONFIRM_HITS and
                        now - info["first_seen"] <=
                        base.CONFIRM_WINDOW_SECONDS):
                    try:
                        best = info["best_frame"].copy()
                        x1, y1, x2, y2 = [
                            int(v) for v in info["best_box"]
                        ]
                        import cv2
                        cv2.rectangle(best, (x1, y1), (x2, y2),
                                      (0, 220, 0), 2)
                        cv2.putText(
                            best, "{} ID:{} {:.2f}".format(
                                animal, track_id, info["best_score"]),
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 220, 0), 2
                        )
                        base.add_event(
                            session_id, animal, track_id,
                            info["best_score"], best, info["best_box"],
                            width, height
                        )
                        alert_manager.notify(animal, track_id)

                        confirmed_ids.add(track_id)
                        active_tracks[track_id] = animal
                    except Exception as error:
                        print("[WILDLIFE EVENT ERROR] {}".format(error),
                              flush=True)

            # Send every confirmed, currently tracked animal to the
            # adaptive audio manager. It handles multiple IDs together.
            AUDIO.update_presence(active_tracks)

            for track_id in list(track_state.keys()):
                info = track_state[track_id]
                if track_id not in active_tracks:
                    if now - info["last_seen"] > base.TRACK_STATE_TTL:
                        del track_state[track_id]
                        deterrent_triggered_ids.discard(track_id)
                elif now - info["first_seen"] > base.CONFIRM_WINDOW_SECONDS:
                    if info["hits"] < base.CONFIRM_HITS:
                        info["hits"] = 0
                        info["best_score"] = -1.0
                        info["best_frame"] = None
                        info["best_box"] = None
                        info["first_seen"] = now

            frame_count += 1
            elapsed = time.time() - fps_started
            if elapsed >= 1.0:
                with base.State.lock:
                    base.State.ai_fps = frame_count / elapsed
                frame_count = 0
                fps_started = time.time()

            with base.State.lock:
                base.State.detections = boxes
                base.State.total_inferences += 1
                base.State.last_error = None

        except Exception as error:
            with base.State.lock:
                base.State.last_error = "AI: " + str(error)
            print("[COMBINED AI ERROR] {}".format(error), flush=True)
            time.sleep(0.05)


# Replace only runtime entry points in memory. No original source file is edited.
base.ai_loop = combined_ai_loop
base.StreamHandler = CombinedStreamHandler


atexit.register(AUDIO.cleanup)


if __name__ == "__main__":
    try:
        base.main()
    finally:
        AUDIO.cleanup()
