"""Live Cloud API Verification Script (DeepSeek / Qwen DashScope / OpenAI-Compatible).

Reads `.env` locally (never commits secrets), verifies live Tier-2 Cloud Teacher LLM
completion with mandatory HIPAA PHI pseudonymization, verifies VLM pill-bottle extraction,
and prints honest runtime provenance + latency without exposing API keys.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from services.common.phi import PHIPseudonymizer  # noqa: E402
from services.llm_platform.serving_client import SelfHostedServingClient  # noqa: E402
from services.voice_multimodal.speech_adapters import VLMClinicalVisionAdapter  # noqa: E402
from world.rpm_ehr_sim.fixtures import generate_pill_bottle_frame  # noqa: E402


async def main() -> None:
    load_dotenv()
    base_url = os.getenv("TEACHER_LLM_BASE_URL", "https://api.deepseek.com/v1")
    api_key = os.getenv("TEACHER_LLM_API_KEY", "").strip()
    model = os.getenv("TEACHER_LLM_MODEL", "deepseek-chat")

    print(f"[verify_live_apis] Target base_url={base_url} | model={model}")
    if not api_key:
        print(
            "[verify_live_apis] TEACHER_LLM_API_KEY is empty in .env.\n"
            "  - For DeepSeek: set TEACHER_LLM_BASE_URL=https://api.deepseek.com/v1, "
            "TEACHER_LLM_MODEL=deepseek-chat\n"
            "  - For Qwen DashScope: set TEACHER_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1, "
            "TEACHER_LLM_MODEL=qwen-plus (and qwen-vl-max for VLM)\n"
            "Paste your key into C:\\Users\\YX66v\\Desktop\\carebridge-live\\.env and re-run."
        )
        return

    scrubber = PHIPseudonymizer()
    raw_prompt = (
        "Elena Vance (MRN-104299, phone 555-234-9910) gained +3.4 lbs in 24h and holds a "
        "Furosemide 20mg bottle while her active order is 60mg. Return JSON with action & red_flag."
    )
    scrubbed, n_scrubbed = scrubber.scrub(raw_prompt, known_names=["Elena Vance"])
    print(f"[verify_live_apis] Scrubbed {n_scrubbed} PHI tokens before cloud egress.")

    client = SelfHostedServingClient(
        engine="cloud_teacher",
        base_url=base_url,
        api_key=api_key,
        model=model,
        lora_adapter=None,
    )
    resp = await client.complete(user_suffix=scrubbed, allow_local_fallback=False)
    print(
        f"[verify_live_apis] Live Teacher OK | provenance={resp.provenance} | "
        f"ttft={resp.ttft_ms}ms | total={resp.total_ms}ms | tokens={resp.prompt_tokens}/{resp.completion_tokens}"
    )
    print(f"[verify_live_apis] Response snippet: {resp.content[:240]}")

    vlm_model = os.getenv("VLM_MODEL", "qwen-vl-max" if "dashscope" in base_url else "gpt-4o-mini")
    vlm = VLMClinicalVisionAdapter(base_url=base_url, api_key=api_key, model=vlm_model)
    vlm_res = await vlm.extract_clinical_label(generate_pill_bottle_frame())
    print(
        f"[verify_live_apis] VLM check | provider={vlm_res.provider} | text={vlm_res.extracted_text[:180]}"
    )


if __name__ == "__main__":
    asyncio.run(main())
