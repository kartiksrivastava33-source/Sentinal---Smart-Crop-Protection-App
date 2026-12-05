# -*- coding: utf-8 -*-
"""Adaptive historical behaviour analytics for Smart Crop Protection."""

import csv
import os
from datetime import datetime, timedelta


def _load_events(csv_path, limit=10000):
    rows = []

    if not csv_path or not os.path.isfile(csv_path):
        return rows

    try:
        with open(csv_path, "r") as source:
            reader = csv.reader(source)

            for fields in reader:
                if not fields or fields[0].strip() == "session_id":
                    continue

                try:
                    if len(fields) == 12:
                        timestamp = fields[2]
                        row = {
                            "timestamp": timestamp,
                            "animal": fields[3],
                            "confidence": float(fields[5]),
                            "zone": fields[6],
                            "hour": int(fields[9]),
                            "weekday": fields[10],
                            "month": int(fields[11])
                        }
                    elif len(fields) == 6:
                        timestamp = fields[1]
                        dt = datetime.strptime(
                            timestamp[:19], "%Y-%m-%dT%H:%M:%S"
                        )
                        row = {
                            "timestamp": timestamp,
                            "animal": fields[2],
                            "confidence": float(fields[4]),
                            "zone": "unknown",
                            "hour": dt.hour,
                            "weekday": dt.strftime("%A"),
                            "month": dt.month
                        }
                    else:
                        continue

                    row["datetime"] = datetime.strptime(
                        timestamp[:19], "%Y-%m-%dT%H:%M:%S"
                    )
                    if row["animal"]:
                        rows.append(row)

                    if len(rows) > limit:
                        rows.pop(0)

                except (ValueError, IndexError, TypeError):
                    continue

    except (IOError, csv.Error) as error:
        print("[BEHAVIOR] CSV read error: {}".format(error))

    return rows


def _trend(rows, now):
    recent_start = now - timedelta(days=7)
    previous_start = now - timedelta(days=14)

    recent = [
        r for r in rows
        if recent_start <= r["datetime"] <= now
    ]
    previous = [
        r for r in rows
        if previous_start <= r["datetime"] < recent_start
    ]

    if len(recent) < 3 or len(previous) < 3:
        return {
            "direction": "insufficient_data",
            "recent_7_day_sightings": len(recent),
            "previous_7_day_sightings": len(previous),
            "change_percent": None
        }

    change = 100.0 * (len(recent) - len(previous)) / len(previous)

    if change >= 20:
        direction = "increasing"
    elif change <= -20:
        direction = "decreasing"
    else:
        direction = "stable"

    return {
        "direction": direction,
        "recent_7_day_sightings": len(recent),
        "previous_7_day_sightings": len(previous),
        "change_percent": round(change, 1)
    }


def get_patterns(csv_path):
    rows = _load_events(csv_path)
    by_animal = {}
    by_hour = {}
    by_weekday = {}
    by_month = {}
    by_zone = {}
    animal_by_hour = {}
    animal_by_zone = {}
    confidence = {}

    for row in rows:
        animal = row["animal"]
        hour = str(row["hour"])
        weekday = row["weekday"]
        month = str(row["month"])
        zone = row["zone"]

        by_animal[animal] = by_animal.get(animal, 0) + 1
        by_hour[hour] = by_hour.get(hour, 0) + 1
        by_weekday[weekday] = by_weekday.get(weekday, 0) + 1
        by_month[month] = by_month.get(month, 0) + 1
        by_zone[zone] = by_zone.get(zone, 0) + 1

        key = "{}_{}".format(animal, hour)
        animal_by_hour[key] = animal_by_hour.get(key, 0) + 1

        key = "{}_{}".format(animal, zone)
        animal_by_zone[key] = animal_by_zone.get(key, 0) + 1

        confidence.setdefault(animal, []).append(row["confidence"])

    average_confidence = {}
    for animal, values in confidence.items():
        average_confidence[animal] = round(
            sum(values) / len(values), 3
        )

    now = datetime.now()

    trends = {}
    for animal in by_animal:
        species_rows = [r for r in rows if r["animal"] == animal]
        trends[animal] = _trend(species_rows, now)

    return {
        "total_recorded_sightings": len(rows),
        "by_animal": by_animal,
        "by_hour": by_hour,
        "by_weekday": by_weekday,
        "by_month": by_month,
        "by_zone": by_zone,
        "animal_by_hour": animal_by_hour,
        "animal_by_zone": animal_by_zone,
        "average_confidence_by_animal": average_confidence,
        "species_trends": trends,
        "learning_status": (
            "collecting_data" if len(rows) < 10
            else "historical_patterns_available"
        ),
        "note": (
            "Historical detection patterns, not guaranteed animal behaviour. "
            "Legacy records have unknown zones. Grid cells are camera "
            "image regions, not surveyed farm locations."
        )
    }


def get_risk(csv_path, zone=None, animal=None, now=None):
    """Species-specific relative historical activity index."""

    rows = _load_events(csv_path)
    current = now or datetime.now()

    if not rows:
        return {
            "risk_index": None,
            "level": "insufficient_data",
            "sample_count": 0,
            "meaning": "No historical sightings are available."
        }

    # Establish a separate baseline for each species.
    baseline = [
        r for r in rows
        if (not animal or r["animal"] == animal)
        and (not zone or r["zone"] == zone)
    ]

    matching = [
        r for r in baseline
        if r["hour"] == current.hour
        and r["weekday"] == current.strftime("%A")
    ]

    total_count = len(baseline)
    matching_count = len(matching)

    if total_count < 10 or matching_count < 3:
        return {
            "risk_index": None,
            "level": "insufficient_data",
            "sample_count": matching_count,
            "baseline_sample_count": total_count,
            "animal": animal or "all_species",
            "zone": zone or "all_zones",
            "hour": current.hour,
            "weekday": current.strftime("%A"),
            "is_probability": False,
            "meaning": "Not enough matching historical observations "
                       "to produce a reliable activity score."
        }

    # Smoothed relative frequency within the selected species/zone baseline.
    index = 100.0 * (matching_count + 1.0) / (total_count + 24.0)

    if index >= 20:
        level = "higher_historical_activity"
    elif index >= 8:
        level = "moderate_historical_activity"
    else:
        level = "lower_historical_activity"

    reasons = [
        "{} matching sightings for this hour and weekday".format(
            matching_count
        ),
        "{} total sightings in the selected baseline".format(total_count)
    ]

    return {
        "risk_index": round(min(100.0, index), 1),
        "level": level,
        "sample_count": matching_count,
        "baseline_sample_count": total_count,
        "hour": current.hour,
        "weekday": current.strftime("%A"),
        "zone": zone or "all_zones",
        "animal": animal or "all_species",
        "is_probability": False,
        "reasons": reasons,
        "trend": _trend(baseline, current),
        "meaning": (
            "Relative historical frequency within the selected species "
            "and zone baseline. Not a calibrated probability or live prediction."
        )
    }
