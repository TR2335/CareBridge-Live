"""FastAPI Full-Duplex WebSocket, LiveKit Token, and 2026 AG-UI SSE Server (:8004)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from services.common.config import get_settings
from services.voice_multimodal.ag_ui import AGUIEventBus
from services.voice_multimodal.duplex_engine import FullDuplexVoiceAgent
from services.voice_multimodal.vision_checklist import HomeVisualChecklistEngine, VisualCheckStep


def create_voice_app() -> FastAPI:
    app = FastAPI(title="CareBridge Live — Full-Duplex Multimodal & AG-UI Gateway")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    ag_ui = AGUIEventBus()
    sessions: dict[str, FullDuplexVoiceAgent] = {}
    checklists: dict[str, HomeVisualChecklistEngine] = {}
    app.state.ag_ui = ag_ui
    app.state.sessions = sessions

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "voice_multimodal", "active_sessions": len(sessions)}
        )

    @app.post("/livekit/token")
    def issue_livekit_token(
        room: str = "carebridge-pt-1042", identity: str = "patient-1042"
    ) -> JSONResponse:
        """Issue signed JWT-like token payload for LiveKit WebRTC SFU connection."""
        settings = get_settings()
        header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        claims = {
            "iss": settings.livekit_api_key,
            "sub": identity,
            "exp": int(time.time()) + 3600,
            "video": {"roomJoin": True, "room": room, "canPublish": True, "canSubscribe": True},
        }
        payload_b64 = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        sig = (
            base64.urlsafe_b64encode(
                hmac.new(
                    settings.livekit_api_secret.encode(),
                    f"{header}.{payload_b64}".encode(),
                    hashlib.sha256,
                ).digest()
            )
            .decode()
            .rstrip("=")
        )
        return JSONResponse(
            {
                "url": settings.livekit_url,
                "room": room,
                "identity": identity,
                "token": f"{header}.{payload_b64}.{sig}",
            }
        )

    @app.get("/ag-ui/stream/{thread_id}")
    async def ag_ui_stream(thread_id: str) -> StreamingResponse:
        return StreamingResponse(
            ag_ui.subscribe(thread_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.websocket("/ws/duplex/{session_id}")
    async def duplex_websocket(ws: WebSocket, session_id: str) -> None:
        await ws.accept()
        agent = sessions.setdefault(session_id, FullDuplexVoiceAgent(session_id=session_id))
        checklist = checklists.setdefault(
            session_id, HomeVisualChecklistEngine(patient_id="PT-1042")
        )
        await ag_ui.publish(session_id, "RUN_STARTED", {"runId": session_id})

        try:
            while True:
                raw = await ws.receive_text()
                msg: dict[str, Any] = json.loads(raw)
                kind = msg.get("type")

                if kind == "user_turn":
                    text = str(msg.get("text", ""))
                    wf = await agent.process_user_turn(text)
                    await ag_ui.publish(
                        session_id,
                        "TEXT_MESSAGE_CONTENT",
                        {"role": "assistant", "delta": agent.history[-1]["content"]},
                    )
                    await ag_ui.publish(
                        session_id,
                        "CUSTOM",
                        {"name": "latency_waterfall", "value": wf.to_dict()},
                    )
                    await ws.send_json(
                        {
                            "type": "assistant_turn",
                            "text": agent.history[-1]["content"],
                            "waterfall": wf.to_dict(),
                        }
                    )
                elif kind == "barge_in":
                    b_frame = await agent.handle_barge_in()
                    await ag_ui.publish(
                        session_id,
                        "CUSTOM",
                        {
                            "name": "barge_in",
                            "value": {
                                "cutoff_latency_ms": b_frame.cutoff_latency_ms,
                                "spoken_prefix": b_frame.spoken_prefix,
                            },
                        },
                    )
                    await ws.send_json(
                        {
                            "type": "barge_in_ack",
                            "cutoff_latency_ms": b_frame.cutoff_latency_ms,
                            "spoken_prefix": b_frame.spoken_prefix,
                        }
                    )
                elif kind == "video_frame":
                    img_bytes = base64.b64decode(msg["image_b64"])
                    step_name = msg.get("step")
                    step = VisualCheckStep(step_name) if step_name else None
                    res = checklist.inspect_frame(
                        img_bytes, step=step, ocr_or_vlm_text=str(msg.get("ocr_text", ""))
                    )
                    await ws.send_json(
                        {
                            "type": "vision_assessment",
                            "step": res.step.value,
                            "accepted": res.accepted,
                            "sharpness_score": res.sharpness_score,
                            "coaching_prompt": res.coaching_prompt,
                        }
                    )
        except WebSocketDisconnect:
            await ag_ui.publish(session_id, "RUN_FINISHED", {"runId": session_id})

    return app


app = create_voice_app()
