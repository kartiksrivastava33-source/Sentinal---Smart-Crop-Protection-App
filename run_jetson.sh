#!/bin/bash
set -e
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"
if [ ! -f "$PROJECT_DIR/models/sentinel_yolo_v1_real.engine" ]; then
  echo "Missing models/sentinel_yolo_v1_real.engine"; exit 1
fi
if [ ! -f "$PROJECT_DIR/models/yolov8n.engine" ]; then
  echo "Missing models/yolov8n.engine (person filter)"; exit 1
fi
if [ ! -f "$PROJECT_DIR/models/pest.engine" ]; then
  echo "Missing models/pest.engine"; exit 1
fi
python3 -m py_compile src/*.py
exec python3 -u -m src.combined_runner
