# -*- coding: utf-8 -*-
"""
TensorRT inference and lightweight multi-object tracking for Jetson Nano.

Compatibility target:
  Jetson Nano / JetPack 4.6.x
  Python 3.6
  TensorRT 8.x
  PyTorch CUDA build

The existing TensorRT engines are expected to have:
  wildlife: (1, 3, 640, 640) -> (1, 6, 8400)
  COCO:     (1, 3, 640, 640) -> (1, 84, 8400)

No engine files are modified or rebuilt by this module.
"""
import os

import cv2
import numpy as np
import torch
import tensorrt as trt

NAMES = ["nilgai", "wild_boar"]
INPUT_SIZE = 640


def iou(box_a, box_b):
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - intersection
    return intersection / max(union, 1e-9)


def prep(image):
    """YOLO letterbox preprocessing; returns NCHW float32 input and inverse map."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR image with 3 channels")

    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive")

    ratio = min(float(INPUT_SIZE) / float(width),
                float(INPUT_SIZE) / float(height))
    new_width = max(1, int(round(width * ratio)))
    new_height = max(1, int(round(height * ratio)))

    resized = cv2.resize(image, (new_width, new_height),
                         interpolation=cv2.INTER_LINEAR)
    padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)

    left = (INPUT_SIZE - new_width) // 2
    top = (INPUT_SIZE - new_height) // 2
    padded[top:top + new_height, left:left + new_width] = resized

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw), ratio, left, top


class Model(object):
    """One TensorRT execution context and CUDA buffers per model.

    Supports static, single-input/single-output TensorRT 8 engines using
    FP32 or FP16 bindings. Existing serialized engines are read only.
    """

    def __init__(self, engine_path):
        if not os.path.isfile(engine_path):
            raise IOError("TensorRT engine not found: " + engine_path)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch")

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as engine_file:
            serialized_engine = engine_file.read()

        self.engine = self.runtime.deserialize_cuda_engine(serialized_engine)
        if self.engine is None:
            raise RuntimeError("Could not deserialize TensorRT engine: " +
                               engine_path)

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create TensorRT context: " +
                               engine_path)

        self.input_index = None
        self.output_index = None

        for index in range(self.engine.num_bindings):
            if self.engine.binding_is_input(index):
                if self.input_index is not None:
                    raise RuntimeError("Only one input binding is supported")
                self.input_index = index
            else:
                if self.output_index is not None:
                    raise RuntimeError("Only one output binding is supported")
                self.output_index = index

        if self.input_index is None or self.output_index is None:
            raise RuntimeError(
                "Engine must have exactly one input and one output"
            )

        input_shape = tuple(
            self.engine.get_binding_shape(self.input_index)
        )
        output_shape = tuple(
            self.engine.get_binding_shape(self.output_index)
        )

        if input_shape != (1, 3, INPUT_SIZE, INPUT_SIZE):
            raise RuntimeError(
                "Unexpected input shape {} in {}".format(
                    input_shape, engine_path
                )
            )

        if any(int(dim) <= 0 for dim in output_shape):
            raise RuntimeError(
                "Dynamic/unresolved output shape {} is not supported".format(
                    output_shape
                )
            )

        if len(output_shape) != 3 or output_shape[0] != 1:
            raise RuntimeError(
                "Unexpected output shape {} in {}".format(
                    output_shape, engine_path
                )
            )

        # Accept either YOLO channel-first (1,C,N) or channel-last (1,N,C).
        if output_shape[1] in (6, 84):
            self.output_layout = "channels_first"
            self.num_attributes = int(output_shape[1])
        elif output_shape[2] in (6, 84):
            self.output_layout = "channels_last"
            self.num_attributes = int(output_shape[2])
        else:
            raise RuntimeError(
                "Expected YOLO output with 6 or 84 attributes, got {}".format(
                    output_shape
                )
            )

        self.input_dtype = self._torch_dtype(
            self.engine.get_binding_dtype(self.input_index)
        )
        self.output_dtype = self._torch_dtype(
            self.engine.get_binding_dtype(self.output_index)
        )

        self.output_shape = output_shape
        self.input_tensor = torch.empty(
            input_shape, dtype=self.input_dtype, device="cuda"
        )
        self.output_tensor = torch.empty(
            output_shape, dtype=self.output_dtype, device="cuda"
        )

        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_index] = int(
            self.input_tensor.data_ptr()
        )
        self.bindings[self.output_index] = int(
            self.output_tensor.data_ptr()
        )

        print(
            "[TensorRT] Loaded {} | input {} {} | output {} {}".format(
                os.path.basename(engine_path),
                input_shape, self.input_dtype,
                output_shape, self.output_dtype
            ),
            flush=True
        )

    @staticmethod
    def _torch_dtype(binding_dtype):
        if binding_dtype == trt.float32:
            return torch.float32
        if binding_dtype == trt.float16:
            return torch.float16
        raise RuntimeError(
            "Only FP32 and FP16 TensorRT bindings are supported; got {}".format(
                binding_dtype
            )
        )

    def run(self, image, threshold=0.25, person=False):
        """
        Return [(xyxy_box, confidence, class_id), ...] in source pixels.

        For a COCO engine, person=True selects COCO class 0 (person).
        For the wildlife engine, class IDs 0 and 1 map to NAMES.
        """
        tensor, ratio, left, top = prep(image)

        source = torch.from_numpy(tensor).unsqueeze(0)
        if source.dtype != self.input_dtype:
            source = source.to(dtype=self.input_dtype)
        self.input_tensor.copy_(source)

        stream = torch.cuda.current_stream()
        ok = self.context.execute_async_v2(
            self.bindings, stream.cuda_stream
        )
        if not ok:
            raise RuntimeError(
                "TensorRT execute_async_v2 returned False"
            )

        stream.synchronize()

        predictions = (
            self.output_tensor.detach().float().cpu().numpy()[0]
        )
        if self.output_layout == "channels_first":
            predictions = predictions.T

        if predictions.ndim != 2:
            raise RuntimeError(
                "Unexpected prediction dimensions: {}".format(
                    predictions.shape
                )
            )
        if predictions.shape[1] != self.num_attributes:
            raise RuntimeError(
                "Unexpected prediction layout: {}".format(
                    predictions.shape
                )
            )

        class_scores = predictions[:, 4:]
        if person:
            if class_scores.shape[1] < 1:
                return []
            class_ids = np.zeros(
                (class_scores.shape[0],), dtype=np.int32
            )
            confidences = class_scores[:, 0]
        else:
            class_ids = np.argmax(
                class_scores, axis=1
            ).astype(np.int32)
            confidences = class_scores[
                np.arange(class_scores.shape[0]), class_ids
            ]

        height, width = image.shape[:2]
        indices = np.where(
            np.isfinite(confidences) &
            (confidences >= float(threshold))
        )[0]

        detections = []
        for index in indices:
            center_x, center_y, box_w, box_h = predictions[index, :4]

            if not np.all(np.isfinite(
                    [center_x, center_y, box_w, box_h])):
                continue
            if box_w <= 0 or box_h <= 0:
                continue

            x1 = (center_x - box_w / 2.0 - left) / ratio
            y1 = (center_y - box_h / 2.0 - top) / ratio
            x2 = (center_x + box_w / 2.0 - left) / ratio
            y2 = (center_y + box_h / 2.0 - top) / ratio

            box = [
                max(0.0, min(float(width - 1), float(x1))),
                max(0.0, min(float(height - 1), float(y1))),
                max(0.0, min(float(width - 1), float(x2))),
                max(0.0, min(float(height - 1), float(y2)))
            ]

            if box[2] <= box[0] or box[3] <= box[1]:
                continue

            detections.append((
                box, float(confidences[index]), int(class_ids[index])
            ))

        return self._nms(detections, 0.70)

    @staticmethod
    def _nms(detections, threshold):
        kept = []
        class_ids = sorted(set(item[2] for item in detections))

        for class_id in class_ids:
            group = [
                item for item in detections if item[2] == class_id
            ]
            group.sort(key=lambda item: item[1], reverse=True)

            while group:
                best = group.pop(0)
                kept.append(best)
                group = [
                    item for item in group
                    if iou(best[0], item[0]) < threshold
                ]

        kept.sort(key=lambda item: item[1], reverse=True)
        return kept


class Track(object):
    def __init__(self, track_id, detection):
        self.id = int(track_id)
        self.box = list(detection[0])
        self.score = float(detection[1])
        self.cls = int(detection[2])
        self.miss = 0
        self.vx = 0.0
        self.vy = 0.0
        self.age = 1
        self.hits = 1

    def predicted_box(self):
        # Extrapolate only a short distance; avoid runaway predictions.
        steps = min(self.miss, 6)
        dx = self.vx * steps
        dy = self.vy * steps
        return [
            self.box[0] + dx, self.box[1] + dy,
            self.box[2] + dx, self.box[3] + dy
        ]


class Tracker(object):
    """
    Lightweight motion-assisted tracker.

    It bridges brief detector misses and moderate motion. It is not visual
    re-identification: an animal that leaves the frame may receive a new ID
    when it returns.
    """

    def __init__(self, max_miss=45, min_iou=0.02,
                 max_normalized_distance=1.25):
        self.tracks = []
        self.next_id = 1
        self.max_miss = int(max_miss)
        self.min_iou = float(min_iou)
        self.max_normalized_distance = float(max_normalized_distance)

    def _match(self, tracks, detections):
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        costs = np.ones((len(tracks), len(detections)), dtype=np.float32)
        valid = np.zeros((len(tracks), len(detections)), dtype=bool)

        for ti, track in enumerate(tracks):
            predicted = track.predicted_box()
            pcx = (predicted[0] + predicted[2]) / 2.0
            pcy = (predicted[1] + predicted[3]) / 2.0
            pdiag = max(1.0, (
                (predicted[2] - predicted[0]) ** 2 +
                (predicted[3] - predicted[1]) ** 2
            ) ** 0.5)
            distance_gate = min(
                self.max_normalized_distance + track.miss * 0.025, 1.8
            )

            for di, detection in enumerate(detections):
                if track.cls != int(detection[2]):
                    continue
                box = detection[0]
                dcx = (box[0] + box[2]) / 2.0
                dcy = (box[1] + box[3]) / 2.0
                distance = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
                ddiag = max(1.0, (
                    (box[2] - box[0]) ** 2 +
                    (box[3] - box[1]) ** 2
                ) ** 0.5)
                normalized_distance = distance / max(pdiag, ddiag, 40.0)
                overlap = iou(predicted, box)

                if (overlap >= self.min_iou or
                        normalized_distance <= distance_gate):
                    valid[ti, di] = True
                    distance_cost = min(
                        normalized_distance / max(distance_gate, 1e-6), 1.0
                    )
                    costs[ti, di] = (
                        0.65 * (1.0 - overlap) + 0.35 * distance_cost
                    )

        # Greedy global-cost assignment avoids a SciPy dependency on Nano.
        candidates = []
        for row in range(costs.shape[0]):
            for column in range(costs.shape[1]):
                if valid[row, column] and costs[row, column] < 0.97:
                    candidates.append((float(costs[row, column]), row, column))
        candidates.sort(key=lambda item: item[0])

        matches = []
        used_tracks = set()
        used_detections = set()
        for cost, row, column in candidates:
            if row in used_tracks or column in used_detections:
                continue
            matches.append((row, column))
            used_tracks.add(row)
            used_detections.add(column)

        return (
            matches,
            [i for i in range(len(tracks)) if i not in used_tracks],
            [i for i in range(len(detections)) if i not in used_detections]
        )

    @staticmethod
    def _update_track(track, detection):
        old_cx = (track.box[0] + track.box[2]) / 2.0
        old_cy = (track.box[1] + track.box[3]) / 2.0
        new_cx = (detection[0][0] + detection[0][2]) / 2.0
        new_cy = (detection[0][1] + detection[0][3]) / 2.0
        steps = max(1, track.miss + 1)

        measured_vx = (new_cx - old_cx) / float(steps)
        measured_vy = (new_cy - old_cy) / float(steps)
        track.vx = 0.70 * track.vx + 0.30 * measured_vx
        track.vy = 0.70 * track.vy + 0.30 * measured_vy
        track.box = list(detection[0])
        track.score = float(detection[1])
        track.cls = int(detection[2])
        track.miss = 0
        track.age += steps
        track.hits += 1

    def update(self, detections):
        # ByteTrack-style second pass: weak detections can preserve an existing
        # track but cannot create a new track on their own.
        high = [d for d in detections if float(d[1]) >= 0.25]
        low = [d for d in detections if 0.10 <= float(d[1]) < 0.25]

        matches, unmatched_track_indices, unmatched_high = self._match(
            self.tracks, high
        )
        matched = set()
        for ti, di in matches:
            track = self.tracks[ti]
            self._update_track(track, high[di])
            matched.add(id(track))

        remaining_tracks = [
            self.tracks[i] for i in unmatched_track_indices
        ]
        low_matches, _, _ = self._match(remaining_tracks, low)
        for ti, di in low_matches:
            track = remaining_tracks[ti]
            self._update_track(track, low[di])
            matched.add(id(track))

        for track in self.tracks:
            if id(track) not in matched:
                track.miss += 1
                track.age += 1

        for di in unmatched_high:
            self.tracks.append(Track(self.next_id, high[di]))
            self.next_id += 1

        self.tracks = [
            track for track in self.tracks
            if track.miss <= self.max_miss
        ]
        return [track for track in self.tracks if track.miss == 0]


def person_overlap(animal_box, person_boxes, threshold=0.10):
    """True when a person box overlaps or its centre lies inside animal box."""
    for person_box in person_boxes:
        center_x = (person_box[0] + person_box[2]) / 2.0
        center_y = (person_box[1] + person_box[3]) / 2.0
        if (iou(animal_box, person_box) >= threshold or
                (animal_box[0] <= center_x <= animal_box[2] and
                 animal_box[1] <= center_y <= animal_box[3])):
            return True
    return False
