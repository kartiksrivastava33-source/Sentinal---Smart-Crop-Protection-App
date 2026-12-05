#!/usr/bin/env python3
"""
TEST-ONLY mock of the Jetson Sentinel API, for checking the Android app without the Jetson.
Every value it returns is made up. Do not present its output as real detections.

It copies the response shapes from APP_HANDOVER.md:
  /api/app/health, /api/status, /api/detections, /api/pest/events, /api/events,
  /api/deterrent/status, /api/events/<id>/snapshot.jpg, /stream.mjpg

Run on a laptop:   python3 mock_jetson_server.py            (port 8080)
In the app:        System tab -> Jetson address -> http://<laptop-ip>:8080
Phone and laptop must be on the same Wi-Fi. Python 3.6+ standard library only.
Pillow is optional (pip install pillow): with it, the snapshot and video show test images.
"""
from __future__ import print_function
import io, json, random, sys, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None

PESTS = ["Brown Planthopper", "Brown Planthopper Larva", "Fruit Borer", "Fruit Borer Larva",
         "Leaf Folder", "Leaf Folder Larva", "Stem Borer", "Stem Borer Larva", "Whitefly"]
ANIMALS = ["nilgai", "wild_boar"]
START = time.time()
lock = threading.Lock()
pest_events, wild_events = [], []


def now_iso():
    return datetime.now().isoformat()


def add_events_forever():
    eid = 0
    while True:
        time.sleep(random.uniform(8, 15))
        with lock:
            eid += 1
            if random.random() < 0.7:
                cx, cy = random.random(), random.random()
                pest_events.append({
                    "event_id": eid, "session_id": "TEST-mock", "timestamp": now_iso(),
                    "category": "pest", "class_name": random.choice(PESTS),
                    "confidence": round(random.uniform(0.3, 0.95), 2),
                    "bbox_xyxy": [100.0, 80.0, 180.0, 150.0],
                    "zone": "grid_r%dc%d" % (int(cy * 3), int(cx * 3)),
                    "center_x_norm": round(cx, 3), "center_y_norm": round(cy, 3),
                    "deterrent_triggered": False})
            else:
                wild_events.append({
                    "event_id": eid, "session_id": "TEST-mock", "timestamp": now_iso(),
                    "animal": random.choice(ANIMALS), "tracking_id": random.randint(1, 50),
                    "confidence": round(random.uniform(0.4, 0.97), 2)})


def jpeg(label):
    if Image is None:
        return None
    img = Image.new("RGB", (640, 360), (10, 30, 18))
    d = ImageDraw.Draw(img)
    d.text((20, 20), "MOCK STREAM - TEST DATA", fill=(0, 255, 127))
    d.text((20, 50), label, fill=(230, 245, 233))
    x = int((time.time() * 60) % 560)
    d.rectangle([x, 160, x + 80, 230], outline=(255, 107, 53), width=3)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/app/health":
            return self.send_json({"ok": True, "mock": True, "uptime_s": int(time.time() - START)})
        if path == "/api/status":
            return self.send_json({"mode": "MOCK / TEST DATA", "classes": {"wildlife": ANIMALS, "pests": PESTS},
                                   "thresholds": {"wildlife": 0.35, "person": 0.25, "pest": 0.25}})
        if path == "/api/deterrent/status":
            return self.send_json({"enabled": False, "note": "mock"})
        if path == "/api/detections":
            dets = []
            if random.random() < 0.5:
                dets.append({"category": "pest", "class_name": random.choice(PESTS), "tracking_id": None,
                             "confidence": round(random.uniform(0.3, 0.9), 2), "bbox_xyxy": [1, 2, 3, 4]})
            return self.send_json({"timestamp": now_iso(), "frame_sequence": int(time.time()),
                                   "camera_fps": 25.0, "ai_fps": 4.0, "count": len(dets), "detections": dets})
        if path == "/api/pest/events":
            with lock:
                ev = list(reversed(pest_events))[:50]
            return self.send_json({"count": len(ev), "events": ev})
        if path == "/api/events":
            with lock:
                ev = list(reversed(wild_events))
            return self.send_json({"count": len(ev), "events": ev})
        if path.startswith("/api/events/") and path.endswith("/snapshot.jpg"):
            data = jpeg("Snapshot for event " + path.split("/")[3])
            if data is None:
                self.send_response(404); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/stream.mjpg":
            if Image is None:
                self.send_response(404); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    data = jpeg(now_iso())
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    time.sleep(0.2)
            except (BrokenPipeError, ConnectionResetError):
                return
        self.send_response(404)
        self.end_headers()


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    threading.Thread(target=add_events_forever, daemon=True).start()
    print("MOCK Jetson API (test data only) on http://0.0.0.0:%d" % port)
    Server(("0.0.0.0", port), Handler).serve_forever()
