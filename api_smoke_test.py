#!/usr/bin/env python3
# Python 3.6 compatible API smoke test. Run from any machine with network access.
from __future__ import print_function
import json
import sys
import urllib.request
import urllib.error

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.55.1:8080"
PATHS = [
    "/api/app/health",
    "/api/status",
    "/api/detections",
    "/api/pest/events?limit=20",
    "/api/events",
    "/api/deterrent/status"
]

failed = False
for path in PATHS:
    url = BASE.rstrip("/") + path
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "SmartCrop-Handover-SmokeTest/1.0"}
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read().decode("utf-8")
            json.loads(body)
            print("[PASS] {} -> HTTP {}".format(path, response.getcode()))
    except Exception as error:
        failed = True
        print("[FAIL] {} -> {}".format(path, error))

sys.exit(1 if failed else 0)
