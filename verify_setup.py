from pathlib import Path
import sys

print("Python:", sys.version)
import cv2
import torch
import ultralytics

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Ultralytics:", ultralytics.__version__)

model = Path(__file__).resolve().parent / "models" / "sentinel_yolo_v1_real.pt"
print("Custom wildlife model:", "FOUND" if model.is_file() else "MISSING")
