"""Environment-driven settings for CareBridge Live."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    carebridge_env: Literal["dev", "staging", "prod"] = "dev"
    carebridge_backend: Literal["local", "docker", "prod"] = "local"
    demo_auth_enabled: bool = True
    auth_hmac_secret: str = "dev-only-hmac-secret-change-in-prod"
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Persistence & messaging
    database_url: str = "postgresql://carebridge:carebridge@localhost:5432/carebridge"
    sqlite_path: str = "data/carebridge.db"
    redis_url: str = "redis://localhost:6379/0"
    temporal_address: str = "localhost:7233"

    # LLM Teacher (Cloud OpenAI-compatible)
    teacher_llm_base_url: str = "https://api.deepseek.com/v1"
    teacher_llm_api_key: str = ""
    teacher_llm_model: str = "deepseek-chat"

    # LLM Student (SGLang RadixAttention or vLLM V1)
    student_llm_engine: Literal["sglang", "vllm"] = "sglang"
    student_llm_base_url: str = "http://localhost:8010/v1"
    student_llm_api_key: str = "local-token"
    student_llm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    student_active_lora: str = "careops-v1"

    # Voice & WebRTC
    livekit_url: str = "ws://localhost:7880"
    livekit_api_key: str = "devkey"
    livekit_api_secret: str = "secret"
    voice_mode: Literal["cascaded", "native_s2s"] = "cascaded"
    asr_provider: str = "local_faster_whisper"
    tts_provider: str = "local_kokoro"

    # Sandbox & Portal safety
    sandbox_mode: Literal["auto", "gvisor", "docker", "subprocess"] = "auto"
    sandbox_timeout_seconds: int = Field(default=15, ge=1, le=120)
    allowed_portal_origins: str = (
        "http://127.0.0.1:8101,http://127.0.0.1:8102,"
        "http://localhost:8101,http://localhost:8102,"
        "http://pharmacy-portal:8101,http://dme-lab-portal:8102"
    )

    # Local world URLs
    pharmacy_portal_url: str = "http://127.0.0.1:8101"
    dme_lab_portal_url: str = "http://127.0.0.1:8102"
    rpm_sim_url: str = "http://127.0.0.1:8103"

    @property
    def allowed_origins_set(self) -> set[str]:
        return {o.strip().rstrip("/") for o in self.allowed_portal_origins.split(",") if o.strip()}

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
