"""LiveKit WebRTC SFU Room Worker bridging real audio/video tracks into FullDuplexVoiceAgent.

Runs under `deploy/docker-compose.yml --profile voice` when `livekit` optional dependency
is installed; cleanly importable in zero-daemon local mode.
"""

from __future__ import annotations

import asyncio
from typing import Any

from services.voice_multimodal.duplex_engine import FullDuplexVoiceAgent
from services.voice_multimodal.speech_adapters import CartesiaStreamingTTS, DeepgramNova3Adapter
from services.voice_multimodal.vision_checklist import HomeVisualChecklistEngine


class CareBridgeLiveKitWorker:
    """Connects as a participant to a LiveKit WebRTC room for full-duplex patient calls."""

    def __init__(
        self,
        *,
        livekit_url: str,
        token: str,
        session_id: str,
        patient_id: str,
        agent: FullDuplexVoiceAgent,
        checklist: HomeVisualChecklistEngine,
    ) -> None:
        self.livekit_url = livekit_url
        self.token = token
        self.session_id = session_id
        self.patient_id = patient_id
        self.agent = agent
        self.checklist = checklist
        self.stt = DeepgramNova3Adapter()
        self.tts = CartesiaStreamingTTS()
        self._room: Any = None

    async def connect_and_run(self) -> None:
        """Join LiveKit room and route incoming PCM16 audio frames through VAD & barge-in."""
        from livekit import rtc  # type: ignore[import-not-found]

        room = rtc.Room()
        self._room = room
        audio_buf = bytearray()

        @room.on("track_subscribed")
        def _on_track(track: Any, publication: Any, participant: Any) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                asyncio.create_task(self._consume_audio_track(track, audio_buf))

        await room.connect(self.livekit_url, self.token)

    async def _consume_audio_track(self, track: Any, audio_buf: bytearray) -> None:
        from livekit import rtc  # type: ignore[import-not-found]

        stream = rtc.AudioStream(track)
        async for frame_ev in stream:
            pcm = bytes(frame_ev.frame.data)
            vad_dec = self.agent.vad.process_pcm16(pcm)
            if vad_dec.barge_in_ready and self.agent.state.value == "SPEAKING":
                await self.agent.handle_barge_in()
            if vad_dec.is_speech:
                audio_buf.extend(pcm)
            elif vad_dec.silence_ms >= 320.0 and audio_buf:
                transcript = await self.stt.transcribe_pcm16(bytes(audio_buf))
                audio_buf.clear()
                if transcript.strip():
                    await self.agent.process_user_turn(transcript)

    async def disconnect(self) -> None:
        if self._room is not None:
            await self._room.disconnect()
