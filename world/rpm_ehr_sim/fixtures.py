"""Realistic Hospital-at-Home RPM telemetry datasets, EHR timelines, and synthetic visual frames."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def generate_hf_cgm_bundle(
    patient_id: str = "PT-1042",
    anchor: datetime | None = None,
) -> dict[str, Any]:
    """Generate a realistic 14-day vendor CGM CSV + Smart-Scale/BP/SpO2 JSON bundle.

    Contains:
    - ACC/AHA acute HF weight gain (+3.4 lbs over 24h, +5.8 lbs over 7 days)
    - Nocturnal CGM Level-1 (<70) and Level-2 (<54) hypoglycemia dips + high %CV
    - Orthostatic SBP drop (24 mmHg)
    - Critical refill gap (2 days remaining of Furosemide 60mg)
    """
    now = anchor or datetime(2026, 11, 6, 14, 0, tzinfo=UTC)
    # 14 days * 24 hourly readings = 336 CGM samples
    cgm_rows: list[dict[str, Any]] = []
    glucose_values: list[float] = []
    pattern = [
        142,
        136,
        128,
        118,
        66,
        52,
        63,
        95,
        134,
        168,
        198,
        214,
        186,
        162,
        149,
        138,
        125,
        144,
        179,
        206,
        192,
        165,
        151,
        140,
    ]
    start = now - timedelta(days=14)
    for day in range(14):
        for hour, base in enumerate(pattern):
            ts = start + timedelta(days=day, hours=hour)
            val = float(base + ((day % 3) - 1) * 4)
            glucose_values.append(val)
            cgm_rows.append(
                {
                    "timestamp": ts.isoformat(),
                    "device": "DexcomG7",
                    "glucose_mg_dl": val,
                    "trend": "Flat" if 70 <= val <= 180 else ("Falling" if val < 70 else "Rising"),
                }
            )

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=["timestamp", "device", "glucose_mg_dl", "trend"])
    writer.writeheader()
    writer.writerows(cgm_rows)

    # Smart-scale daily weights over 7 days with acute HF decompensation (+3.4 lbs in 24h, +5.8 lbs in 7d)
    weights = [
        ((now - timedelta(days=7)).isoformat(), 182.0),
        ((now - timedelta(days=5)).isoformat(), 182.6),
        ((now - timedelta(days=3)).isoformat(), 183.5),
        ((now - timedelta(days=2)).isoformat(), 184.1),
        ((now - timedelta(days=1)).isoformat(), 184.4),
        (now.isoformat(), 187.8),
    ]

    vitals_json = {
        "patient_id": patient_id,
        "window_days": 14,
        "weights": weights,
        "spo2_readings_pct": [95.0, 94.0, 93.0, 91.0, 89.0],
        "bp_readings": [
            {"posture": "supine", "sbp": 128, "dbp": 76},
            {"posture": "standing", "sbp": 104, "dbp": 64},
        ],
        "covered_days": 22,
        "observation_days": 30,
        "days_supply_remaining": 2,
    }

    return {
        "patient_id": patient_id,
        "cgm_csv": csv_buf.getvalue(),
        "vitals_json": json.dumps(vitals_json, indent=2),
        "reference": {
            "cgm_mg_dl": glucose_values,
            "weights": weights,
            "covered_days": 22,
            "observation_days": 30,
            "days_supply_remaining": 2,
        },
    }


def generate_pill_bottle_frame(
    output_path: Path | None = None,
    drug_label: str = "FUROSEMIDE 20 MG TABLET",
    rx_date: str = "RX DATE: 2026-10-12",
    patient_name: str = "VANCE, ELENA",
) -> bytes:
    """Create a deterministic synthetic pill-bottle camera frame for VLM checklist testing."""
    img = Image.new("RGB", (640, 480), color=(238, 242, 247))
    draw = ImageDraw.Draw(img)
    # Amber bottle silhouette + white pharmacy label
    draw.rounded_rectangle(
        [180, 90, 460, 420], radius=24, fill=(180, 95, 25), outline=(90, 45, 10), width=4
    )
    draw.rectangle([210, 50, 430, 95], fill=(245, 245, 245), outline=(140, 140, 140), width=3)
    draw.rectangle([198, 145, 442, 345], fill=(255, 255, 255), outline=(180, 180, 180), width=2)
    draw.text((215, 165), "METRO PHARMACY #402", fill=(20, 40, 80))
    draw.text((215, 195), f"PATIENT: {patient_name}", fill=(20, 20, 20))
    draw.text((215, 225), drug_label, fill=(180, 20, 20))
    draw.text((215, 255), "TAKE 1 TABLET BY MOUTH DAILY", fill=(30, 30, 30))
    draw.text((215, 285), rx_date, fill=(60, 60, 60))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
    return data
