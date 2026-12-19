"""Home-Health DME & Mobile Nursing / Phlebotomy Referral Portal (No-API HTML App, :8102).

Models a no-API regional post-acute vendor portal used by Care Transitions Coordinators to
schedule clinician-approved home cellular scale / BP cuff DME delivery and mobile phlebotomy
draws during the 48-hour post-discharge Transitional Care Management (TCM) window.
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime
from typing import Any

from fastapi import Cookie, FastAPI, Form, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

app = FastAPI(title="Home-Health DME & Mobile Lab Portal (No-API)")

VALID_USER = "hah_scheduler"
VALID_PASS = "labbridge2026"

SESSIONS: set[str] = set()
DISPATCH_BY_IDEM: dict[str, dict[str, Any]] = {}
DISPATCH_LIST: list[dict[str, Any]] = []


def reset_portal_state() -> None:
    SESSIONS.clear()
    DISPATCH_BY_IDEM.clear()
    DISPATCH_LIST.clear()


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 16px; color: #1b2430; }}
    header {{ background: #0f5132; color: #fff; padding: 12px 18px; border-radius: 6px; margin-bottom: 18px; }}
    .card {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 14px; margin: 14px 0; }}
    button {{ background: #198754; color: #fff; border: none; padding: 8px 14px; border-radius: 4px; cursor: pointer; }}
    input, select {{ padding: 6px 8px; border: 1px solid #94a3b8; border-radius: 4px; margin: 4px 0; width: 320px; }}
  </style>
</head>
<body>
  <header><strong>HomeCare DME &amp; Post-Discharge Referral Portal v2.9</strong> — Care Transitions Coordinator</header>
  {body}
</body>
</html>"""
    )


@app.get("/", response_class=HTMLResponse)
def index(session_id: str | None = Cookie(default=None)) -> Response:
    if session_id and session_id in SESSIONS:
        return RedirectResponse(url="/schedule", status_code=303)
    return RedirectResponse(url="/login", status_code=303)


@app.get("/login", response_class=HTMLResponse)
def login_form() -> HTMLResponse:
    return _page(
        "DME/Lab Login",
        """
        <div class="card">
          <h2>Mobile Lab & DME Scheduler Login</h2>
          <form method="post" action="/login">
            <div><label for="username">Username</label><br/>
              <input id="username" name="username" type="text" required /></div>
            <div><label for="password">Password</label><br/>
              <input id="password" name="password" type="password" required /></div>
            <button id="login-submit" type="submit">Sign In</button>
          </form>
        </div>
        """,
    )


@app.post("/login")
def login_submit(username: str = Form(...), password: str = Form(...)) -> Response:
    if username == VALID_USER and password == VALID_PASS:
        sid = secrets.token_hex(16)
        SESSIONS.add(sid)
        resp = RedirectResponse(url="/schedule", status_code=303)
        resp.set_cookie("session_id", sid, httponly=True)
        return resp
    return _page(
        "Login Failed", "<p role='alert'>Invalid credentials.</p><a href='/login'>Back</a>"
    )


@app.get("/schedule", response_class=HTMLResponse)
def schedule_page(session_id: str | None = Cookie(default=None)) -> Response:
    if not session_id or session_id not in SESSIONS:
        return RedirectResponse(url="/login", status_code=303)
    return _page(
        "Schedule Mobile Lab / DME",
        """
        <div class="card">
          <h2>Dispatch Home Phlebotomy or DME Replacement</h2>
          <form method="post" action="/schedule/submit">
            <div><label for="patient_id">Patient ID</label><br/>
              <input id="patient_id" name="patient_id" required placeholder="PT-1042" /></div>
            <div><label for="service_code">Service / Equipment</label><br/>
              <select id="service_code" name="service_code">
                <option value="DME_CELLULAR_SCALE_CUFF">Home DME Referral: Cellular Scale + Bluetooth BP Cuff</option>
                <option value="HOME_HEALTH_RN_VISIT">Post-Discharge Home-Health RN Transitional Visit</option>
                <option value="BMP_POTASSIUM_STAT">Home Mobile Phlebotomy: EHR-Ordered STAT BMP + Potassium</option>
                <option value="BP_CUFF_CELLULAR">DME Replacement: Cellular Bluetooth BP Cuff</option>
                <option value="PULSE_OX_BT">DME Replacement: Bluetooth Pulse Oximeter</option>
              </select></div>
            <div><label for="window">Dispatch Window</label><br/>
              <select id="window" name="window">
                <option value="TOMORROW_0800_1100">Tomorrow 08:00 - 11:00 AM</option>
                <option value="TODAY_1400_1700">Today STAT 14:00 - 17:00 PM</option>
              </select></div>
            <div><label for="idempotency_key">Idempotency Key</label><br/>
              <input id="idempotency_key" name="idempotency_key" required placeholder="cbk_..." /></div>
            <div><label for="clinician_approval_id">Clinician Approval ID</label><br/>
              <input id="clinician_approval_id" name="clinician_approval_id" required placeholder="MD-APPROVAL-..." /></div>
            <button id="dispatch-submit" type="submit">Confirm Dispatch</button>
          </form>
        </div>
        """,
    )


@app.post("/schedule/submit")
def schedule_submit(
    session_id: str | None = Cookie(default=None),
    patient_id: str = Form(...),
    service_code: str = Form(...),
    window: str = Form(...),
    idempotency_key: str = Form(...),
    clinician_approval_id: str = Form(...),
) -> Response:
    if not session_id or session_id not in SESSIONS:
        return RedirectResponse(url="/login", status_code=303)

    existing = DISPATCH_BY_IDEM.get(idempotency_key)
    if existing:
        return _page(
            "Dispatch Already Scheduled",
            f"""
            <div class="card" id="confirmation-box" data-duplicate="true">
              <h2>Duplicate Dispatch Prevented</h2>
              <p>Confirmation ID: <strong id="confirmation-id">{existing["confirmation_id"]}</strong></p>
            </div>
            """,
        )

    conf_id = f"DMELAB-{len(DISPATCH_LIST) + 5001}"
    record = {
        "confirmation_id": conf_id,
        "patient_id": patient_id,
        "service_code": service_code,
        "window": window,
        "idempotency_key": idempotency_key,
        "clinician_approval_id": clinician_approval_id,
        "created_at": datetime.now(UTC).isoformat(),
    }
    DISPATCH_BY_IDEM[idempotency_key] = record
    DISPATCH_LIST.append(record)
    return _page(
        "Dispatch Confirmed",
        f"""
        <div class="card" id="confirmation-box" data-duplicate="false">
          <h2>Home Lab / DME Dispatch Scheduled</h2>
          <p>Confirmation ID: <strong id="confirmation-id">{conf_id}</strong></p>
          <p>Patient: {patient_id} | Service: {service_code} | Window: {window}</p>
        </div>
        """,
    )


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse(
        {"status": "ok", "portal": "dme_lab", "dispatches_count": len(DISPATCH_LIST)}
    )


@app.get("/_test/audit")
def test_audit() -> JSONResponse:
    return JSONResponse({"dispatches_count": len(DISPATCH_LIST), "dispatches": DISPATCH_LIST})


@app.post("/_test/reset")
def test_reset() -> JSONResponse:
    reset_portal_state()
    return JSONResponse({"reset": True})
