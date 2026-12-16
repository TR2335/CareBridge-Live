"""One-command local stack launcher for CareBridge Live (World Portals + Unified Gateway).

Starts:
- Legacy Specialty Pharmacy Portal (:8101)
- Home-Health DME & Mobile Lab Portal (:8102)
- RPM & EHR Webhook Simulator (:8103)
- CareBridge Live Unified 4-Plane Control-Plane Gateway (:8000)

Then start `cd apps/web && npm run dev` to interact live at http://localhost:3000.
"""

from __future__ import annotations

import threading
import time

import uvicorn

from services.gateway.app import app as gateway_app
from world.dme_lab_portal.app import app as dme_app
from world.pharmacy_portal.app import app as pharmacy_app
from world.rpm_ehr_sim.app import app as sim_app


def _serve(asgi_app, port: int, name: str) -> None:
    print(f"[carebridge] starting {name} on http://127.0.0.1:{port}")
    uvicorn.run(asgi_app, host="127.0.0.1", port=port, log_level="warning")


def main() -> None:
    threads = [
        threading.Thread(target=_serve, args=(pharmacy_app, 8101, "pharmacy_portal"), daemon=True),
        threading.Thread(target=_serve, args=(dme_app, 8102, "dme_lab_portal"), daemon=True),
        threading.Thread(target=_serve, args=(sim_app, 8103, "rpm_ehr_sim"), daemon=True),
    ]
    for t in threads:
        t.start()
    time.sleep(0.8)
    print(
        "[carebridge] All world portals online. Launching Unified Gateway on http://127.0.0.1:8000"
    )
    print(
        "[carebridge] Open API Docs: http://127.0.0.1:8000/docs | Next.js Console: http://127.0.0.1:3000"
    )
    uvicorn.run(gateway_app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
