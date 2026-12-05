# -*- coding: utf-8 -*-
"""Pest YOLO TensorRT detector for Jetson Nano / Python 3.6 / TRT 8.2."""
import os
import cv2
import numpy as np
import torch
import tensorrt as trt

from src.trt_detector import prep, iou

PEST_NAMES = [
    "Brown Planthopper",
    "Brown Planthopper Larva",
    "Fruit Borer",
    "Fruit Borer Larva",
    "Leaf Folder",
    "Leaf Folder Larva",
    "Stem Borer",
    "Stem Borer Larva",
    "Whitefly"
]


class PestModel(object):
    def __init__(self, engine_path):
        if not os.path.isfile(engine_path):
            raise IOError("Pest engine missing: " + engine_path)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable to PyTorch")

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as engine_file:
            self.engine = self.runtime.deserialize_cuda_engine(
                engine_file.read()
            )
        if self.engine is None:
            raise RuntimeError("Could not deserialize pest TensorRT engine")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create pest execution context")

        self.input_index = None
        self.output_index = None
        for index in range(self.engine.num_bindings):
            if self.engine.binding_is_input(index):
                self.input_index = index
            else:
                self.output_index = index

        input_shape = tuple(self.engine.get_binding_shape(self.input_index))
        self.output_shape = tuple(
            self.engine.get_binding_shape(self.output_index)
        )
        if input_shape != (1, 3, 640, 640):
            raise RuntimeError("Unexpected pest input shape: {}".format(
                input_shape
            ))
        if self.output_shape != (1, 13, 8400):
            raise RuntimeError("Unexpected pest output shape: {}".format(
                self.output_shape
            ))

        self.input_dtype = self._torch_dtype(
            self.engine.get_binding_dtype(self.input_index)
        )
        self.output_dtype = self._torch_dtype(
            self.engine.get_binding_dtype(self.output_index)
        )
        self.input_tensor = torch.empty(
            input_shape, dtype=self.input_dtype, device="cuda"
        )
        self.output_tensor = torch.empty(
            self.output_shape, dtype=self.output_dtype, device="cuda"
        )
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_index] = int(
            self.input_tensor.data_ptr()
        )
        self.bindings[self.output_index] = int(
            self.output_tensor.data_ptr()
        )
        print("[PEST] Loaded engine | input {} | output {}".format(
            input_shape, self.output_shape
        ), flush=True)

    @staticmethod
    def _torch_dtype(binding_dtype):
        if binding_dtype == trt.float16:
            return torch.float16
        if binding_dtype == trt.float32:
            return torch.float32
        raise RuntimeError("Unsupported TensorRT dtype: {}".format(
            binding_dtype
        ))

    def run(self, image, threshold=0.25):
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
            raise RuntimeError("Pest TensorRT inference returned False")
        stream.synchronize()

        pred = self.output_tensor.detach().float().cpu().numpy()[0].T
        class_scores = pred[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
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
            cx, cy, bw, bh = pred[index, :4]
            if not np.all(np.isfinite([cx, cy, bw, bh])):
                continue
            if bw <= 0 or bh <= 0:
                continue

            x1 = (cx - bw / 2.0 - left) / ratio
            y1 = (cy - bh / 2.0 - top) / ratio
            x2 = (cx + bw / 2.0 - left) / ratio
            y2 = (cy + bh / 2.0 - top) / ratio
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

        # Class-wise NMS; avoids suppressing overlapping different pest classes.
        kept = []
        for class_id in range(len(PEST_NAMES)):
            group = [d for d in detections if d[2] == class_id]
            group.sort(key=lambda item: item[1], reverse=True)
            while group:
                best = group.pop(0)
                kept.append(best)
                group = [
                    item for item in group
                    if iou(best[0], item[0]) < 0.60
                ]
        return sorted(kept, key=lambda item: item[1], reverse=True)
