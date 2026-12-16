"""Temporal Client Dispatcher bridging Gateway REST endpoints to live Temporal Workflows.

When a Temporal Server is reachable (`TEMPORAL_ADDRESS`), starts real durable
`PostDischargePathwayWorkflow` executions, sends `clinician_approval` / `red_flag_escalation`
Signals, and executes `get_snapshot` Queries. Falls back cleanly to local gateway mode in
zero-daemon dev when `CAREBRIDGE_ENV == "dev"`.
"""

from __future__ import annotations

from typing import Any

from temporalio.client import Client

from services.common.schemas import ClinicianApprovalDecision
from services.orchestrator.workflows import PathwayInput, PostDischargePathwayWorkflow


class TemporalPathwayDispatcher:
    """Thin production Temporal client adapter with explicit mode reporting."""

    def __init__(
        self, temporal_address: str = "localhost:7233", task_queue: str = "carebridge-pathways"
    ) -> None:
        self.temporal_address = temporal_address
        self.task_queue = task_queue
        self._client: Client | None = None

    async def try_connect(self) -> Client | None:
        if self._client is not None:
            return self._client
        try:
            self._client = await Client.connect(self.temporal_address)
            return self._client
        except Exception:
            return None

    async def start_pathway(self, inp: PathwayInput) -> dict[str, Any] | None:
        client = await self.try_connect()
        if client is None:
            return None
        handle = await client.start_workflow(
            PostDischargePathwayWorkflow.run,
            inp,
            id=inp.pathway_id,
            task_queue=self.task_queue,
        )
        snap = await handle.query(PostDischargePathwayWorkflow.get_snapshot)
        snap["execution_backend"] = "temporal_live"
        return snap

    async def signal_approval(
        self, pathway_id: str, decision: ClinicianApprovalDecision
    ) -> dict[str, Any] | None:
        client = await self.try_connect()
        if client is None:
            return None
        handle = client.get_workflow_handle(pathway_id)
        await handle.signal(
            PostDischargePathwayWorkflow.clinician_approval,
            decision.model_dump(mode="json"),
        )
        snap = await handle.query(PostDischargePathwayWorkflow.get_snapshot)
        snap["execution_backend"] = "temporal_live"
        return snap

    async def signal_red_flag(self, pathway_id: str, reason: str) -> bool:
        client = await self.try_connect()
        if client is None:
            return False
        handle = client.get_workflow_handle(pathway_id)
        await handle.signal(PostDischargePathwayWorkflow.red_flag_escalation, reason)
        return True
