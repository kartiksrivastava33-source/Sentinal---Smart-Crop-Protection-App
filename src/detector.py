import argparse
import csv
import platform
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import cast
from src.alert_manager import AlertManager
import cv2
from ultralytics import YOLO
from ultralytics.engine.results import Results

try:
    from src.deterrent import DeterrentController
except ImportError:
    from deterrent import DeterrentController


# This file lives in <project>/src/detector.py.
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

WILDLIFE_MODEL = MODELS_DIR / "sentinel_yolo_v1_real.pt"
PERSON_MODEL = MODELS_DIR / "yolov8n.pt"
TRACKER_CONFIG = ROOT / "bytetrack_custom.yaml"

ALLOWED_CLASSES = {"nilgai", "wild_boar"}

# Event de-duplication settings. These affect event logging, not detection.
SAME_SIGHTING_SECONDS = 15.0
SAME_SIGHTING_IOU = 0.45
SAME_SIGHTING_CENTER_DISTANCE = 0.025  # fraction of frame diagonal
SAME_SIGHTING_MIN_AREA_RATIO = 0.50
SAME_SIGHTING_MAX_AREA_RATIO = 2.00


def first_result(output: object) -> Results | None:
    """
    Return the first Ultralytics Results object safely.

    A Results object itself must never be iterated: Results implements
    __getitem__, and an empty detection result can raise IndexError.
    """
    if isinstance(output, Results):
        return output

    if output is None:
        return None

    if isinstance(output, (list, tuple)):
        if not output:
            return None
        item = output[0]
        return item if isinstance(item, Results) else None

    try:
        iterator = iter(cast(Iterable[object], output))
    except TypeError:
        return None

    item = next(iterator, None)
    return item if isinstance(item, Results) else None


def ensure_tracker_config() -> None:
    """Create a project-local ByteTrack configuration if one is absent."""
    if TRACKER_CONFIG.exists():
        return

    TRACKER_CONFIG.write_text(
        "\n".join(
            [
                "tracker_type: bytetrack",
                "track_high_thresh: 0.25",
                "track_low_thresh: 0.10",
                "new_track_thresh: 0.25",
                "track_buffer: 60",
                "match_thresh: 0.80",
                "fuse_score: True",
                "",
            ]
        ),
        encoding="utf-8",
    )


def box_iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-union for two xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def box_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def center_inside(inner_box: list[float], outer_box: list[float]) -> bool:
    cx, cy = box_center(inner_box)
    return (
        outer_box[0] <= cx <= outer_box[2]
        and outer_box[1] <= cy <= outer_box[3]
    )


def overlaps_person(
    wildlife_box: list[float],
    person_boxes: list[list[float]],
    threshold: float,
) -> bool:
    """Suppress likely human-as-animal detections; no person boxes are shown."""
    for person_box in person_boxes:
        if (
            box_iou(wildlife_box, person_box) >= threshold
            or center_inside(person_box, wildlife_box)
        ):
            return True
    return False


class EventManager:
    """
    Logs one event per distinct recent sighting, not one per video frame.

    Known tracker IDs update their sighting's latest bounding box on every
    frame. If ByteTrack assigns a new ID shortly afterward, the new ID can be
    attached to the existing sighting when its box is spatially consistent.

    This is short-term spatial de-duplication, not visual re-identification.
    It cannot prove that two detections belong to the same physical animal.
    """

    def __init__(self, frame_diagonal: float, duplicate_window: float):
        self.frame_diagonal = max(frame_diagonal, 1.0)
        self.duplicate_window = duplicate_window
        self.seen_track_ids: set[tuple[str, int]] = set()
        self.recent_sightings: list[dict] = []
        self.sighting_count = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.duplicate_window
        self.recent_sightings = [
            item for item in self.recent_sightings
            if item["last_seen"] >= cutoff
        ]

    def _find_matching_sighting(
        self,
        animal: str,
        box: list[float],
        now: float,
    ) -> dict | None:
        self._prune(now)
        current_area = max(box_area(box), 1.0)
        cx, cy = box_center(box)

        candidates = [
            item for item in self.recent_sightings
            if item["animal"] == animal
            and now - item["last_seen"] <= self.duplicate_window
        ]

        # Prefer the strongest overlap; otherwise use close centers plus
        # a similar box size. This is deliberately conservative.
        best_match = None
        best_iou = 0.0

        for previous in candidates:
            previous_area = max(previous["area"], 1.0)
            area_ratio = current_area / previous_area

            if not (
                SAME_SIGHTING_MIN_AREA_RATIO
                <= area_ratio
                <= SAME_SIGHTING_MAX_AREA_RATIO
            ):
                continue

            overlap = box_iou(box, previous["box"])
            if overlap >= SAME_SIGHTING_IOU and overlap > best_iou:
                best_match = previous
                best_iou = overlap

        if best_match is not None:
            return best_match

        for previous in candidates:
            previous_area = max(previous["area"], 1.0)
            area_ratio = current_area / previous_area

            if not (
                SAME_SIGHTING_MIN_AREA_RATIO
                <= area_ratio
                <= SAME_SIGHTING_MAX_AREA_RATIO
            ):
                continue

            px, py = previous["center"]
            distance = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5

            if distance <= self.frame_diagonal * SAME_SIGHTING_CENTER_DISTANCE:
                return previous

        return None

    def register(
        self,
        animal: str,
        track_id: int,
        box: list[float],
        now: float,
    ) -> bool:
        """Update an existing sighting or return True for a genuinely new one."""
        track_key = (animal, track_id)
        self._prune(now)

        # First check whether this exact tracker ID is already associated
        # with a sighting. Update its latest position so later ID switches
        # can be compared against where the animal was most recently seen.
        for sighting in self.recent_sightings:
            if track_key in sighting["track_ids"]:
                sighting["box"] = list(box)
                sighting["center"] = box_center(box)
                sighting["area"] = box_area(box)
                sighting["last_seen"] = now
                return False

        if track_key in self.seen_track_ids:
            # Its old sighting aged out of the short-term spatial cache.
            # Do not create a second event for the same ID in this session.
            return False

        self.seen_track_ids.add(track_key)

        # ByteTrack may have switched IDs for an animal that is still near
        # its last observed location. Attach the new ID to that sighting.
        matching_sighting = self._find_matching_sighting(animal, box, now)
        if matching_sighting is not None:
            matching_sighting["track_ids"].add(track_key)
            matching_sighting["box"] = list(box)
            matching_sighting["center"] = box_center(box)
            matching_sighting["area"] = box_area(box)
            matching_sighting["last_seen"] = now
            return False

        self.recent_sightings.append(
            {
                "animal": animal,
                "track_ids": {track_key},
                "box": list(box),
                "center": box_center(box),
                "area": box_area(box),
                "last_seen": now,
            }
        )
        self.sighting_count += 1
        return True


def create_event_logger():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    event_path = OUTPUT_DIR / "detection_events.csv"
    write_header = not event_path.exists() or event_path.stat().st_size == 0

    handle = event_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(handle)

    if write_header:
        writer.writerow(
            [
                "session_id",
                "timestamp",
                "animal",
                "tracking_id",
                "confidence",
                "snapshot_path",
            ]
        )
        handle.flush()

    return handle, writer


def save_snapshot(frame, animal: str, track_id: int) -> str:
    snapshot_dir = OUTPUT_DIR / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = snapshot_dir / f"{animal}_id{track_id}_{stamp}.jpg"

    return str(image_path) if cv2.imwrite(str(image_path), frame) else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Crop Protection: Nilgai and Wild Boar monitoring"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--enable-deterrent",
        action="store_true",
        help="Enable the physical Jetson relay deterrent (OFF by default)",
    )
    parser.add_argument(
        "--deterrent-pin",
        type=int,
        default=18,
        help="GPIO pin number; verify BOARD/BCM wiring before enabling",
    )
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--person-confidence", type=float, default=0.35)
    parser.add_argument("--person-overlap", type=float, default=0.10)
    parser.add_argument(
        "--duplicate-window",
        type=float,
        default=SAME_SIGHTING_SECONDS,
        help="Seconds used to suppress nearby duplicate events after an ID switch",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated video in outputs/",
    )
    args = parser.parse_args()

    for name in ("confidence", "person_confidence", "person_overlap"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")

    if args.duplicate_window < 0:
        parser.error("--duplicate-window cannot be negative")

    return args


def main() -> None:
    args = parse_args()

    for model_path in (WILDLIFE_MODEL, PERSON_MODEL):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required model not found: {model_path}")

    ensure_tracker_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading custom wildlife model...")
    wildlife_model = YOLO(str(WILDLIFE_MODEL))

    print("Loading internal person-filter model...")
    person_model = YOLO(str(PERSON_MODEL))

    print("Wildlife model classes:", wildlife_model.names)
    available_classes = {
        str(name).strip().lower()
        for name in wildlife_model.names.values()
    }
    if not ALLOWED_CLASSES.issubset(available_classes):
        raise ValueError(
            f"Expected model classes {ALLOWED_CLASSES}, found {available_classes}"
        )

    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Try --camera 1."
        )

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    event_handle = None
    video_writer = None
    event_manager: EventManager | None = None
    window_name = "Smart Crop Protection - Wildlife Monitoring"
    deterrent = DeterrentController(
        enabled=args.enable_deterrent,
        pin=args.deterrent_pin,
        active_level=1,
        inactive_level=0,
        duration_seconds=5.0,
        cooldown_seconds=30.0,
        gpio_mode="BOARD",
    )

    try:
        event_handle, event_writer = create_event_logger()

        print("\nSMART CROP PROTECTION STARTED")
        print("Detection: Nilgai and Wild Boar")
        print("Human filtering: ON (not displayed)")
        print("Tracking: ByteTrack")
        print("Duplicate event suppression:", args.duplicate_window, "seconds")
        print("Event logging and snapshots: ON")
        print("Video recording:", "ON" if args.save_video else "OFF")
        print("Deterrent:", "ENABLED" if args.enable_deterrent else "DISABLED (safe default)")
        print("Press Q to quit.\n")

        while True:
            deterrent.update()
            ok, frame = camera.read()
            if not ok:
                print("Camera frame could not be read; stopping.")
                break

            frame_height, frame_width = frame.shape[:2]
            if event_manager is None:
                diagonal = (frame_width * frame_width + frame_height * frame_height) ** 0.5
                event_manager = EventManager(diagonal, args.duplicate_window)

            # 1. Person detection is internal only.
            person_output = person_model.predict(
                source=frame,
                conf=args.person_confidence,
                classes=[0],
                verbose=False,
            )
            person_result = first_result(person_output)

            person_boxes: list[list[float]] = []
            if person_result is not None and person_result.boxes is not None:
                for person_box in person_result.boxes:
                    person_boxes.append(
                        person_box.xyxy[0].cpu().numpy().astype(float).tolist()
                    )

            # 2. Wildlife detection and tracking.
            wildlife_output = wildlife_model.track(
                source=frame,
                persist=True,
                tracker=str(TRACKER_CONFIG),
                conf=args.confidence,
                verbose=False,
            )
            wildlife_result = first_result(wildlife_output)

            nilgai_count = 0
            wildboar_count = 0
            pending_events: list[tuple[str, int, float]] = []

            if wildlife_result is not None and wildlife_result.boxes is not None:
                for box in wildlife_result.boxes:
                    coordinates = (
                        box.xyxy[0].cpu().numpy().astype(float).tolist()
                    )
                    class_id = int(box.cls[0])
                    animal = str(wildlife_model.names[class_id]).strip().lower()

                    if animal not in ALLOWED_CLASSES:
                        continue

                    if overlaps_person(
                        coordinates,
                        person_boxes,
                        args.person_overlap,
                    ):
                        continue

                    x1, y1, x2, y2 = map(int, coordinates)
                    confidence = float(box.conf[0])

                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0])

                    if animal == "nilgai":
                        nilgai_count += 1
                    else:
                        wildboar_count += 1

                    # Register only tracked detections. Detections without an
                    # ID remain visible but are not counted as unique events.
                    if track_id is not None and event_manager.register(
                        animal,
                        track_id,
                        coordinates,
                        time.monotonic(),
                    ):
                        pending_events.append((animal, track_id, confidence))

                    label = (
                        f"{animal} | ID: {track_id} | {confidence:.2f}"
                        if track_id is not None
                        else f"{animal} | {confidence:.2f}"
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 220, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 220, 0),
                        2,
                    )

            # 3. On-screen counts: detections in this frame, not unique animals.
            unique_sightings = (
                event_manager.sighting_count if event_manager is not None else 0
            )

            cv2.putText(
                frame,
                f"Nilgai in frame: {nilgai_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Wild Boar in frame: {wildboar_count}",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"New sighting events (session): {unique_sightings}",
                (20, 101),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )

            # 4. Save one CSV row and snapshot for each accepted new sighting.
            # Frame is already annotated, so snapshots contain the detection box.
            for animal, track_id, confidence in pending_events:
                timestamp = datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )
                snapshot_path = save_snapshot(frame, animal, track_id)

                event_writer.writerow(
                    [
                        session_id,
                        timestamp,
                        animal,
                        track_id,
                        round(confidence, 4),
                        snapshot_path,
                    ]
                )
                event_handle.flush()

                print(
                    f"[NEW SIGHTING] {animal} | ID: {track_id} | "
                    f"confidence: {confidence:.2f}"
                )
                if args.enable_deterrent:
                    deterrent.activate()

            # 5. Display.
            cv2.imshow(window_name, frame)

            # 6. Optional video recording.
            if args.save_video:
                if video_writer is None:
                    height, width = frame.shape[:2]
                    fourcc = int.from_bytes(b"mp4v", byteorder="little")
                    video_path = OUTPUT_DIR / f"wildlife_{session_id}.mp4"

                    video_writer = cv2.VideoWriter(
                        str(video_path),
                        fourcc,
                        20.0,
                        (width, height),
                    )
                    if not video_writer.isOpened():
                        video_writer.release()
                        video_writer = None
                        raise RuntimeError(
                            f"Could not create video file: {video_path}"
                        )

                    print("Recording to:", video_path)

                video_writer.write(frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    finally:
        deterrent.cleanup()
        camera.release()

        if video_writer is not None:
            video_writer.release()

        if event_handle is not None:
            event_handle.close()

        cv2.destroyAllWindows()

        total_sightings = (
            event_manager.sighting_count if event_manager is not None else 0
        )
        print("\nMonitoring stopped.")
        print("Session ID:", session_id)
        print("Deduplicated new sighting events:", total_sightings)
        print("Event history:", OUTPUT_DIR / "detection_events.csv")
        print("Snapshots:", OUTPUT_DIR / "snapshots")


if __name__ == "__main__":
    main()
