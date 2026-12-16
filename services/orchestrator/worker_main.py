"""Standalone Production Temporal Worker Entrypoint for CareBridge Live.

Connects to `TEMPORAL_ADDRESS`, registers `PostDischargePathwayWorkflow` and
`PathwayActivities` (Telemetry Sandbox + Playwright SoM Browser Agent + Idempotency Ledger),
and serves the `carebridge-pathways` task queue inside Docker or Kubernetes.
"""

from __future__ import annotations

import asyncio

from temporalio.client import Client
from temporalio.worker import Worker

from services.common.config import get_settings
from services.orchestrator.ledger import OrderIdempotencyLedger
from services.orchestrator.workflows import PathwayActivities, PostDischargePathwayWorkflow
from services.sandboxes.browser_agent import HealthPortalBrowserAgent
from services.sandboxes.telemetry_sandbox import TelemetrySandbox


async def run_worker() -> None:
    settings = get_settings()
    client = await Client.connect(settings.temporal_address)
    activities = PathwayActivities(
        sandbox=TelemetrySandbox(
            mode=settings.sandbox_mode,
            timeout_seconds=settings.sandbox_timeout_seconds,
        ),
        browser_agent=HealthPortalBrowserAgent(allowed_origins=settings.allowed_origins_set),
        ledger=OrderIdempotencyLedger("data/order_ledger.db"),
        pharmacy_portal_url=settings.pharmacy_portal_url,
        dme_lab_portal_url=settings.dme_lab_portal_url,
    )
    worker = Worker(
        client,
        task_queue="carebridge-pathways",
        workflows=[PostDischargePathwayWorkflow],
        activities=[
            activities.run_telemetry_audit_activity,
            activities.execute_portal_order_activity,
        ],
    )
    print(f"[temporal-worker] Listening on {settings.temporal_address} (queue=carebridge-pathways)")
    await worker.run()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
