"""Milestone 8 Live Full-Stack Browser E2E Test (Next.js Console + Live Unified Gateway + Portals).

Boots real live processes:
- Legacy Pharmacy Portal (:18101)
- Home DME & Mobile Lab Portal (:18102)
- Unified 4-Plane Control-Plane Gateway (:18000)
- Next.js 15 Production Console (:13000)

Drives real headless Playwright Chromium to http://127.0.0.1:13000 and clicks through
all 4 tabs end-to-end, verifying real WebSocket replies, AG-UI SSE snapshots, live
Set-of-Mark browser frames, bi-temporal SQL as-of queries, HIPAA erasure, and live RLVR!
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from playwright.async_api import async_playwright

from services.common.config import Settings
from services.gateway.app import create_gateway_app
from world.dme_lab_portal.app import app as dme_app
from world.dme_lab_portal.app import reset_portal_state as reset_dme
from world.pharmacy_portal.app import app as pharmacy_app
from world.pharmacy_portal.app import reset_portal_state as reset_pharmacy


class _ServerThread:
    def __init__(self, asgi_app, port: int) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self._server = uvicorn.Server(
            uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                if httpx.get(f"{self.url}/healthz", timeout=0.5).status_code == 200:
                    return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError(f"Server failed to start on {self.url}")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


@pytest.mark.integration
@pytest.mark.browser
async def test_live_fullstack_nextjs_and_gateway_all_four_tabs(tmp_path: Path) -> None:
    reset_pharmacy()
    reset_dme()
    p_srv = _ServerThread(pharmacy_app, 18101)
    d_srv = _ServerThread(dme_app, 18102)
    p_srv.start()
    d_srv.start()

    gw_settings = Settings(
        carebridge_env="dev",
        carebridge_backend="local",
        sqlite_path=str(tmp_path / "ui_e2e_mem.db"),
        cors_allowed_origins="http://127.0.0.1:3000,http://localhost:3000",
        pharmacy_portal_url=p_srv.url,
        dme_lab_portal_url=d_srv.url,
    )
    gw_app = create_gateway_app(
        settings_override=gw_settings,
        ledger_db_path=str(tmp_path / "ui_e2e_ledger.db"),
        audit_db_path=str(tmp_path / "ui_e2e_audit.db"),
        pharmacy_url=p_srv.url,
        dme_url=d_srv.url,
    )
    gw_srv = _ServerThread(gw_app, 8000)
    gw_srv.start()

    web_dir = Path(__file__).resolve().parents[1] / "apps" / "web"
    web_proc = subprocess.Popen(
        ["cmd", "/c", "npm", "run", "start", "--", "-p", "3000"],
        cwd=str(web_dir),
        env={**os.environ, "NEXT_PUBLIC_GATEWAY_URL": "http://127.0.0.1:8000"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        # Wait for Next.js production server on :3000
        deadline = time.time() + 20.0
        while time.time() < deadline:
            try:
                if httpx.get("http://127.0.0.1:3000", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("Next.js console failed to start on :3000")

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page(viewport={"width": 1280, "height": 900})
            await page.goto("http://127.0.0.1:3000", wait_until="networkidle")

            # Gateway online + WS live + AG-UI SSE live badges
            await page.wait_for_selector("text=GATEWAY: ONLINE", timeout=10000)
            await page.wait_for_selector("text=WS: LIVE", timeout=10000)
            await page.wait_for_selector("text=AG-UI: LIVE", timeout=10000)

            # Tab 1: Live Pill-Bottle PNG Check -> STALE_BOTTLE_DOSE_CONFLICT
            await page.click("text=Test Synthetic Bottle PNG")
            await page.wait_for_selector("text=STALE_BOTTLE_DOSE_CONFLICT", timeout=10000)

            # Tab 1: Live Red-Flag Preemption over WebSocket
            await page.fill(
                "input[type='text']",
                "No chest pain, but I got dizzy standing up and pulse-ox says 87%!",
            )
            await page.click("button:has-text('Send')")
            await page.wait_for_selector("text=PREEMPT", timeout=10000)

            # Tab 2: Trigger Proactive RPM Weight Spike -> Approve -> Real Playwright Portal Receipts + SoM Frame!
            await page.click("text=2. Temporal Pathway, Sandbox & Portals")
            await page.click("text=Trigger Proactive RPM Weight Spike")
            await page.wait_for_selector("text=AWAITING_CLINICIAN_APPROVAL", timeout=15000)

            await page.click("text=Approve & Execute (Clinician RBAC)")
            await page.wait_for_selector("text=GRADUATED", timeout=30000)
            await page.wait_for_selector("text=PHARM-1001", timeout=10000)
            await page.wait_for_selector("text=DMELAB-5001", timeout=10000)
            await page.wait_for_selector(
                "img[alt='Live Playwright Set-of-Mark portal frame']", timeout=10000
            )
            await page.click("text=Export HL7 FHIR R4 & CMS CPT Audit")
            await page.wait_for_selector("text=CPT_99496", timeout=10000)

            # Tab 3: Bi-Temporal As-Of Nov 02 (40mg) vs Nov 06 (60mg) -> HIPAA Erasure (0/0/0)
            await page.click("text=3. Bi-Temporal Med-Rec, HIPAA & Audit")
            await page.click("text=As-Of Nov 02 (40mg)")
            await page.wait_for_selector("text=Furosemide 40mg", timeout=10000)
            await page.click("text=As-Of Nov 06 (60mg)")
            await page.wait_for_selector("text=Furosemide 60mg", timeout=10000)
            await page.click("text=Execute HIPAA Privacy Erasure")
            await page.wait_for_selector("text=0 / 0 / 0", timeout=10000)

            # Tab 4: Live Multi-Turn GiGPO Episode + 7-Vector Clinical Safety Canaries
            await page.click("text=4. SGLang / vLLM FinOps & Async RLVR")
            await page.click("text=Run Live 4-Rollout GiGPO Episode")
            await page.wait_for_selector("text=expert_safe", timeout=20000)
            await page.click("text=Run 7-Vector Clinical Canaries")
            await page.wait_for_selector("text=7/7 CAUGHT", timeout=10000)

            await browser.close()
    finally:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(web_proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            web_proc.terminate()
        try:
            web_proc.wait(timeout=5)
        except Exception:
            web_proc.kill()
        gw_srv.stop()
        p_srv.stop()
        d_srv.stop()
