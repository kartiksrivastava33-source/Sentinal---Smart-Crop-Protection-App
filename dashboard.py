from __future__ import annotations

import csv
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
EVENT_FILE = OUTPUT_DIR / "detection_events.csv"
ALERT_FILE = OUTPUT_DIR / "alerts.csv"

st.set_page_config(page_title="Smart Crop Protection", page_icon="🌾", layout="wide")
st.title("🌾 Smart Crop Protection")
st.caption("Wildlife monitoring — Nilgai and Wild Boar")

left, right = st.columns([4, 1])
with right:
    if st.button("↻ Refresh data", use_container_width=True):
        st.rerun()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            return [dict(row) for row in csv.DictReader(f)]
    except (OSError, csv.Error) as exc:
        st.error(f"Could not read {path.name}: {exc}")
        return []


def parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


events = []
for row in read_csv(EVENT_FILE):
    animal = (row.get("animal") or "").strip().lower()
    timestamp = parse_timestamp(row.get("timestamp", ""))
    if animal in {"nilgai", "wild_boar"} and timestamp:
        row["animal"] = animal
        row["_dt"] = timestamp
        events.append(row)

# Current-day summary is derived from timestamps; nothing is deleted at midnight.
today = date.today()
today_events = [event for event in events if event["_dt"].date() == today]
today_counts = Counter(event["animal"] for event in today_events)
session_ids = {event.get("session_id", "") for event in today_events if event.get("session_id")}

st.subheader(f"Today's overview — {today.strftime('%d %B %Y')}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Nilgai sightings today", today_counts["nilgai"])
m2.metric("Wild Boar sightings today", today_counts["wild_boar"])
m3.metric("Total sightings today", len(today_events))
m4.metric("Monitoring sessions today", len(session_ids))
st.caption("Counts are deduplicated sighting events, not guaranteed counts of distinct physical animals. Historical records are retained.")

st.divider()
chart_col, video_col = st.columns([1, 1])
with chart_col:
    st.subheader("Today's sightings")
    if today_events:
        st.bar_chart({"Sighting events": {"Nilgai": today_counts["nilgai"], "Wild Boar": today_counts["wild_boar"]}})
    else:
        st.info("No wildlife sighting events recorded today.")
with video_col:
    st.subheader("Latest recorded video")
    videos = sorted(OUTPUT_DIR.glob("wildlife_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True) if OUTPUT_DIR.exists() else []
    if videos:
        st.caption(videos[0].name)
        st.video(str(videos[0]))
    else:
        st.write("No recording found. Start the detector with `--save-video`.")

st.divider()
st.subheader("Historical event records")
valid_dates = sorted({event["_dt"].date() for event in events}, reverse=True)
options = ["All dates"] + [d.isoformat() for d in valid_dates]
default = today.isoformat() if today in valid_dates else "All dates"
selected_date = st.selectbox("Choose a date", options, index=options.index(default))
animal_filter = st.selectbox("Filter by animal", ["All", "Nilgai", "Wild Boar"])
filtered = events
if selected_date != "All dates":
    chosen = date.fromisoformat(selected_date)
    filtered = [e for e in filtered if e["_dt"].date() == chosen]
if animal_filter == "Nilgai":
    filtered = [e for e in filtered if e["animal"] == "nilgai"]
elif animal_filter == "Wild Boar":
    filtered = [e for e in filtered if e["animal"] == "wild_boar"]
filtered.sort(key=lambda e: e["_dt"], reverse=True)

if filtered:
    rows = [{"Timestamp": e.get("timestamp", ""), "Animal": e["animal"].replace("_", " ").title(),
             "Tracking ID": e.get("tracking_id", ""), "Confidence": e.get("confidence", ""),
             "Session": e.get("session_id", "")} for e in filtered]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    export_fields = ["session_id", "timestamp", "animal", "tracking_id", "confidence", "snapshot_path"]
    export_rows = [{key: e.get(key, "") for key in export_fields} for e in filtered]
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=export_fields)
    writer.writeheader()
    writer.writerows(export_rows)
    st.download_button("Download selected events (CSV)", buffer.getvalue(), "wildlife_events.csv", "text/csv")
else:
    st.write("No events match the selected filters.")

st.divider()
st.subheader("Recent snapshots")
snapshot_events = [e for e in filtered if e.get("snapshot_path") and Path(e["snapshot_path"]).is_file()]
if snapshot_events:
    cols = st.columns(4)
    for i, event in enumerate(snapshot_events[:8]):
        with cols[i % 4]:
            st.image(event["snapshot_path"], caption=f"{event['animal'].replace('_', ' ').title()} | {event.get('timestamp', '')}", use_container_width=True)
else:
    st.write("No snapshots available for the selected filters.")

st.divider()
st.subheader("Alert history")
alerts = []
for row in read_csv(ALERT_FILE):
    dt = parse_timestamp(row.get("timestamp", ""))
    if dt:
        row["_dt"] = dt
        alerts.append(row)
alerts.sort(key=lambda e: e["_dt"], reverse=True)
if alerts:
    st.dataframe([{"Timestamp": a.get("timestamp", ""), "Animal": (a.get("animal", "").replace("_", " ").title()),
                   "Tracking ID": a.get("tracking_id", ""), "Message": a.get("message", "")} for a in alerts[:100]],
                 use_container_width=True, hide_index=True)
else:
    st.write("No alerts logged yet.")

st.caption("The detector runs separately. This dashboard refreshes when you press Refresh data; it does not control the camera or hardware.")
