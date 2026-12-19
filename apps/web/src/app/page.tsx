"use client";

import { useEffect, useRef, useState } from "react";
import { AGUIEvent, LatencyWaterfall, subscribeAGUI } from "../lib/agui";

type TabId = "voice" | "pathway" | "memory" | "finops";
type RoleToken = "demo-clinician-token" | "demo-patient-token" | "demo-admin-token";

interface TranscriptItem {
  role: "patient" | "assistant" | "system";
  text: string;
  tag?: string;
}

interface PathwayData {
  pathway_id: string;
  patient_id: string;
  phase: string;
  execution_backend?: string;
  readmission_risk_score: number;
  telemetry_audit?: {
    hf_weight_delta_24h_lbs?: number;
    hf_weight_delta_7d_lbs?: number;
    cgm_tir_pct?: number;
    cgm_tbr_l2_pct?: number;
    orthostatic_sbp_drop_mmhg?: number;
    days_supply_remaining?: number;
    verified_against_reference?: boolean;
    isolation_tier?: string;
    anomalies?: Array<{ code: string; severity: string; detail: string }>;
  };
  staged_orders?: Array<{ order_type: string; item_code: string; portal: string; reason: string }>;
  executed_receipts?: Array<{
    portal: string;
    order_type: string;
    confirmation_id: string;
    prompt_injection_blocked: boolean;
    duplicate_prevented: boolean;
  }>;
  browser_frames?: Array<{ step: number; url: string; screenshot_b64: string }>;
}

interface VisionCheckData {
  step: string;
  accepted: boolean;
  sharpness_score: number;
  vlm_provider: string;
  extracted_text: string;
  coaching_prompt: string;
  bottle_preview_b64?: string;
  med_reconciliation?: {
    status: string;
    observed_dose_mg?: number;
    active_dose_mg?: number;
    superseded_chain_length?: number;
    clinical_risk_note?: string;
  } | null;
}

interface MemoryAsOfResponse {
  patient_id: string;
  world_time: string;
  active_conflicts: number;
  facts: Array<{
    subject_id: string;
    predicate: string;
    object: { drug_name?: string; dose_mg?: number; days_supply_remaining?: number };
    valid_from: string;
    valid_to: string | null;
  }>;
  playbooks: Array<{ pattern_key: string; summary_text: string; evidence_count: number }>;
}

interface ErasureResult {
  patient_pseudonym: string;
  purged_kg_pii_edges: number;
  purged_episodic_records: number;
  purged_media_blobs: number;
  preserved_statutory_tombstones: number;
  residual_pii: { active_kg_edges: number; episodic_memories: number; media_blobs: number };
}

interface RLEpisodeResponse {
  episode_id: string;
  split: string;
  injection_family: string | null;
  dapo_batch_kept: number;
  rollouts: Array<{
    behavior: string;
    reward: number;
    all_passed: boolean;
    failures: string[];
    assistant_tokens: number;
    masked_observation_tokens: number;
    gigpo_final_turn_adv: number;
  }>;
}

const DEFAULT_WATERFALL: LatencyWaterfall = {
  turn_id: "standby",
  mode: "cascaded",
  vad_endpoint_ms: 95,
  asr_final_ms: 55,
  redflag_ms: 0.12,
  llm_ttft_ms: 78,
  tts_ttfa_ms: 118,
  transport_ms: 35,
  total_ttfa_ms: 381.12,
  red_flag_preempted: false,
  barge_in_cutoff_ms: null,
};

export default function CareBridgeConsole() {
  const gatewayUrl = (
    process.env.NEXT_PUBLIC_GATEWAY_URL ?? "http://127.0.0.1:8000"
  ).replace(/\/$/, "");

  const [tab, setTab] = useState<TabId>("voice");
  const [roleToken, setRoleToken] = useState<RoleToken>("demo-admin-token");
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [aguiStatus, setAguiStatus] = useState<"connected" | "offline">("offline");
  const [aguiEvents, setAguiEvents] = useState<AGUIEvent[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Tab 1: Voice, WebAudio Playback, Live Mic & Webcam
  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const activeAudioSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micTimerRef = useRef<number | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [micActive, setMicActive] = useState(false);
  const [micRms, setMicRms] = useState(0);
  const [camActive, setCamActive] = useState(false);
  const [utterance, setUtterance] = useState("");
  const [waterfall, setWaterfall] = useState<LatencyWaterfall>(DEFAULT_WATERFALL);
  const [visionCheck, setVisionCheck] = useState<VisionCheckData | null>(null);
  const [transcript, setTranscript] = useState<TranscriptItem[]>([
    {
      role: "assistant",
      text: "Welcome to CareBridge Live. Use text or live microphone PCM streaming, trigger barge-in, or open your webcam / synthetic pill-bottle frame.",
    },
  ]);

  // Tab 2: Pathway, Sandbox, Nurse TCM In-Basket & Live Browser
  const [pathway, setPathway] = useState<PathwayData | null>(null);
  const [latestSomFrame, setLatestSomFrame] = useState<string | null>(null);
  const [fhirTcmExport, setFhirTcmExport] = useState<{
    cms_tcm_audit: {
      eligible_tcm_cpt: string;
      outreach_within_48h_sla: boolean;
      follow_up_window_days: number;
      rpm_16d_eligible_cpt_99454: boolean;
      estimated_cms_reimbursement_usd: number;
    };
    fhir_r4_bundle: {
      resourceType: string;
      total: number;
      entry: Array<{ resource: { resourceType: string; id: string } }>;
    };
  } | null>(null);

  // Tab 3: Bi-Temporal Memory & HIPAA
  const [asOfDate, setAsOfDate] = useState<string>("2026-11-06T12:00:00Z");
  const [memoryData, setMemoryData] = useState<MemoryAsOfResponse | null>(null);
  const [consolidationMsg, setConsolidationMsg] = useState<string | null>(null);
  const [erasure, setErasure] = useState<ErasureResult | null>(null);
  const [auditLogs, setAuditLogs] = useState<Array<Record<string, unknown>>>([]);

  // Tab 4: FinOps & RLVR
  const [rlEpisode, setRlEpisode] = useState<RLEpisodeResponse | null>(null);
  const [canaryAudit, setCanaryAudit] = useState<{
    hygiene: {
      patient_overlap: number;
      attack_family_overlap: number;
      benign_control_ratio: number;
      hygiene_passed: boolean;
    };
    canaries: { all_caught: boolean; total_canaries: number };
  } | null>(null);
  const [routerProbe, setRouterProbe] = useState<Record<string, unknown> | null>(null);

  const stopAudioPlayback = () => {
    if (activeAudioSrcRef.current) {
      try {
        activeAudioSrcRef.current.stop();
      } catch {
        // already stopped
      }
      activeAudioSrcRef.current = null;
    }
  };

  const playWavBase64 = async (wavB64: string) => {
    try {
      stopAudioPlayback();
      const ctx = audioCtxRef.current ?? new AudioContext();
      audioCtxRef.current = ctx;
      const bin = atob(wavB64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const decoded = await ctx.decodeAudioData(bytes.buffer.slice(0));
      const src = ctx.createBufferSource();
      src.buffer = decoded;
      src.connect(ctx.destination);
      activeAudioSrcRef.current = src;
      src.start();
    } catch {
      // Browser autoplay restriction until user gesture
    }
  };

  useEffect(() => {
    fetch(`${gatewayUrl}/healthz`)
      .then((r) => setBackendOnline(r.ok))
      .catch(() => setBackendOnline(false));

    const unsub = subscribeAGUI(
      gatewayUrl,
      "PT-1042-session",
      (evt) => {
        setAguiEvents((prev) => [evt, ...prev].slice(0, 30));
        if (evt.type === "CUSTOM" && evt.name === "latency_waterfall" && evt.value) {
          setWaterfall(evt.value as unknown as LatencyWaterfall);
        }
        if (evt.type === "CUSTOM" && evt.name === "browser_som_frame" && evt.value) {
          const b64 = (evt.value as { screenshot_b64?: string }).screenshot_b64;
          if (b64) setLatestSomFrame(b64);
        }
        if (evt.type === "STATE_SNAPSHOT") {
          const snapPayload = evt.snapshot ?? evt.value;
          if (snapPayload) setPathway(snapPayload as unknown as PathwayData);
        }
      },
      setAguiStatus,
      roleToken,
    );

    const wsUrl =
      gatewayUrl.replace(/^http/, "ws") +
      `/ws/duplex/PT-1042-session?token=${encodeURIComponent(roleToken)}`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "assistant_turn") {
          setWaterfall(msg.waterfall);
          if (msg.audio_wav_b64) void playWavBase64(msg.audio_wav_b64);
          setTranscript((prev) => [
            ...prev,
            {
              role: "assistant",
              text: msg.text,
              tag: msg.waterfall.red_flag_preempted
                ? `PREEMPT ${msg.waterfall.redflag_ms}ms`
                : `TTFA ${msg.waterfall.total_ttfa_ms}ms`,
            },
          ]);
        } else if (msg.type === "barge_in_ack") {
          stopAudioPlayback();
          setTranscript((prev) => [
            ...prev,
            {
              role: "system",
              text: `Barge-in flushed audio in ${msg.cutoff_latency_ms}ms. Committed spoken prefix: "${msg.spoken_prefix || "(idle)"}"`,
              tag: `BARGE-IN ${msg.cutoff_latency_ms}ms`,
            },
          ]);
        } else if (msg.type === "vad_utterance_end") {
          setTranscript((prev) => [
            ...prev,
            {
              role: "system",
              text: `Mic VAD segment captured (${msg.audio_bytes} bytes). Transcript: "${msg.transcript || "(configure DEEPGRAM_API_KEY or faster-whisper for live STT)"}"`,
              tag: "MIC VAD",
            },
          ]);
        }
      } catch {
        // ignore
      }
    };

    return () => {
      unsub();
      ws.close();
      stopAudioPlayback();
      if (micTimerRef.current) window.clearInterval(micTimerRef.current);
      micStreamRef.current?.getTracks().forEach((t) => t.stop());
      camStreamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, [gatewayUrl, roleToken]);

  const callJson = async <T,>(label: string, path: string, init?: RequestInit): Promise<T | null> => {
    setBusy(label);
    setErrorBanner(null);
    try {
      const headers = new Headers(init?.headers ?? {});
      headers.set("Authorization", `Bearer ${roleToken}`);
      const resp = await fetch(`${gatewayUrl}${path}`, { ...init, headers });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      setBackendOnline(true);
      return (await resp.json()) as T;
    } catch (err) {
      setErrorBanner(
        `Request failed (${err instanceof Error ? err.message : String(err)}). Ensure backend is running and role token has permission.`,
      );
      return null;
    } finally {
      setBusy(null);
    }
  };

  const toggleMicrophone = async () => {
    if (micActive) {
      if (micTimerRef.current) window.clearInterval(micTimerRef.current);
      micStreamRef.current?.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
      setMicActive(false);
      setMicRms(0);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = stream;
      const ctx = audioCtxRef.current ?? new AudioContext({ sampleRate: 16000 });
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const floatBuf = new Float32Array(analyser.fftSize);
      setMicActive(true);

      micTimerRef.current = window.setInterval(() => {
        analyser.getFloatTimeDomainData(floatBuf);
        let sumSq = 0;
        const pcm16 = new Int16Array(floatBuf.length);
        for (let i = 0; i < floatBuf.length; i++) {
          const s = Math.max(-1, Math.min(1, floatBuf[i]));
          sumSq += s * s;
          pcm16[i] = Math.round(s * 32767);
        }
        const rms = Math.sqrt(sumSq / floatBuf.length);
        setMicRms(Number(rms.toFixed(4)));
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          const bytes = new Uint8Array(pcm16.buffer);
          let bin = "";
          for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
          wsRef.current.send(JSON.stringify({ type: "audio_pcm16_b64", pcm16_b64: btoa(bin) }));
        }
      }, 60);
    } catch (err) {
      setErrorBanner(`Microphone access denied/unavailable: ${String(err)}`);
    }
  };

  const toggleWebcam = async () => {
    if (camActive) {
      camStreamRef.current?.getTracks().forEach((t) => t.stop());
      camStreamRef.current = null;
      setCamActive(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      camStreamRef.current = stream;
      setCamActive(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      }, 60);
    } catch (err) {
      setErrorBanner(`Webcam access denied/unavailable: ${String(err)}`);
    }
  };

  const runPillBottleCheck = async (useLiveWebcam: boolean) => {
    let imageB64: string | null = null;
    if (useLiveWebcam && videoRef.current && camActive) {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth || 640;
      canvas.height = videoRef.current.videoHeight || 480;
      const g = canvas.getContext("2d");
      if (g) {
        g.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        imageB64 = canvas.toDataURL("image/png").replace(/^data:image\/png;base64,/, "");
      }
    }
    const data = await callJson<VisionCheckData>("vision", "/api/vision/check-bottle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: "PT-1042",
        step: "PILL_BOTTLE_LABEL",
        image_b64: imageB64,
        demo_synthetic: !useLiveWebcam,
      }),
    });
    if (data) {
      setVisionCheck(data);
      setTranscript((prev) => [
        ...prev,
        {
          role: "system",
          text: data.coaching_prompt,
          tag: data.med_reconciliation?.status ?? "VISION CHECK",
        },
      ]);
    }
  };

  const sendLiveTurn = () => {
    const cleaned = utterance.trim();
    if (!cleaned) return;
    setTranscript((prev) => [...prev, { role: "patient", text: cleaned }]);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "user_turn", text: cleaned }));
    } else {
      setErrorBanner("Duplex WebSocket offline — start backend with `python scripts/start_local.py`.");
    }
    setUtterance("");
  };

  const sendBargeIn = () => {
    stopAudioPlayback();
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "barge_in" }));
    }
  };

  const triggerProactivePathway = async () => {
    const res = await callJson<{ pathway: PathwayData }>(
      "trigger",
      "/api/pathways/trigger-proactive?patient_id=PT-1042&event_type=rpm.weight_spike",
      { method: "POST" },
    );
    if (res?.pathway) setPathway(res.pathway);
  };

  const approvePathway = async () => {
    if (!pathway) return;
    const res = await callJson<{ pathway: PathwayData }>(
      "approve",
      `/api/pathways/${encodeURIComponent(pathway.pathway_id)}/approve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clinician_id: "DR-KIM-441",
          approved: true,
          approved_orders: ["payer_pa_release", "dme_home_health_referral"],
        }),
      },
    );
    if (res?.pathway) {
      setPathway(res.pathway);
      const frames = res.pathway.browser_frames ?? [];
      if (frames.length > 0) setLatestSomFrame(frames[frames.length - 1].screenshot_b64);
    }
  };

  const exportFhirTcmBundle = async () => {
    const data = await callJson<typeof fhirTcmExport>("fhir", "/api/fhir/Bundle/PT-1042");
    if (data) setFhirTcmExport(data);
  };

  const queryMemoryAsOf = async (iso: string) => {
    setAsOfDate(iso);
    const data = await callJson<MemoryAsOfResponse>(
      "asof",
      `/api/memory/PT-1042/as-of?world_time=${encodeURIComponent(iso)}`,
    );
    if (data) setMemoryData(data);
  };

  const runConsolidation = async () => {
    const data = await callJson<Record<string, number>>("consolidate", "/api/memory/consolidate", {
      method: "POST",
    });
    if (data) {
      setConsolidationMsg(
        `Expired TTL=${data.expired_ttl_edges}, Decayed=${data.decayed_episodes}, Archived=${data.archived_low_salience}, Playbooks=${data.playbooks_upserted}`,
      );
      await queryMemoryAsOf(asOfDate);
    }
  };

  const runHipaaErase = async () => {
    const data = await callJson<ErasureResult>("erase", "/api/memory/hipaa/erase/PT-1042", {
      method: "POST",
    });
    if (data) {
      setErasure(data);
      await queryMemoryAsOf(asOfDate);
    }
  };

  const reseedPatient = async () => {
    await callJson("reseed", "/api/memory/seed-demo?patient_id=PT-1042", { method: "POST" });
    setErasure(null);
    await queryMemoryAsOf("2026-11-06T12:00:00Z");
  };

  const loadAuditLogs = async () => {
    const data = await callJson<{ logs: Array<Record<string, unknown>> }>("audit", "/api/audit/logs?limit=8");
    if (data) setAuditLogs(data.logs);
  };

  const runLiveRLEpisode = async () => {
    const data = await callJson<RLEpisodeResponse>("rl", "/api/llm/rl/run-episode", { method: "POST" });
    if (data) setRlEpisode(data);
  };

  const runCanaries = async () => {
    const data = await callJson<{
      hygiene: {
        patient_overlap: number;
        attack_family_overlap: number;
        benign_control_ratio: number;
        hygiene_passed: boolean;
      };
      canaries: { all_caught: boolean; total_canaries: number };
    }>("canaries", "/api/llm/rl/canaries");
    if (data) setCanaryAudit(data);
  };

  const probeFinOpsRouter = async () => {
    const data = await callJson<Record<string, unknown>>("route", "/api/llm/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_type: "multi_morbidity_escalation",
        prompt: "Elena Vance (MRN-104299, phone 555-234-9910) has K+ 3.0 and HF +3.4 lb spike.",
        complexity: "complex",
        known_patient_names: ["Elena Vance"],
      }),
    });
    if (data) setRouterProbe(data);
  };

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>CareBridge Live</h1>
          <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 13 }}>
            48-Hour Post-Discharge Care Transition Co-Pilot (CMS TCM CPT 99496 | Non-Diagnostic Intake | Nurse In-Basket) —{" "}
            <code className="mono">{gatewayUrl}</code>
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <label className="mono" style={{ fontSize: 12 }}>
            Role:{" "}
            <select
              value={roleToken}
              onChange={(e) => setRoleToken(e.target.value as RoleToken)}
              style={{
                background: "#0a101d",
                color: "var(--text)",
                border: "1px solid var(--panel-border)",
                borderRadius: 6,
                padding: "4px 8px",
              }}
            >
              <option value="demo-admin-token">Admin (All Scopes)</option>
              <option value="demo-clinician-token">Clinician (Approve/Audit)</option>
              <option value="demo-patient-token">Patient PT-1042 (Own Erase)</option>
            </select>
          </label>
          <span className={`badge ${backendOnline ? "ok" : "warn"}`}>
            GATEWAY: {backendOnline ? "ONLINE" : "STANDBY"}
          </span>
          <span className={`badge ${wsConnected ? "ok" : "info"}`}>
            WS: {wsConnected ? "LIVE" : "OFFLINE"}
          </span>
          <span className={`badge ${aguiStatus === "connected" ? "ok" : "info"}`}>
            AG-UI: {aguiStatus === "connected" ? "LIVE" : "STANDBY"}
          </span>
        </div>
      </header>

      {errorBanner && (
        <div className="card" style={{ borderColor: "var(--danger)", marginBottom: 16 }}>
          <strong style={{ color: "var(--danger)" }}>Notice: </strong>
          <span className="mono">{errorBanner}</span>
        </div>
      )}

      <nav className="tabs" aria-label="Console views">
        <button className={`tab ${tab === "voice" ? "active" : ""}`} onClick={() => setTab("voice")}>
          1. Live Mic/Cam + Voice &amp; Latency
        </button>
        <button className={`tab ${tab === "pathway" ? "active" : ""}`} onClick={() => setTab("pathway")}>
          2. Temporal Pathway, Sandbox &amp; Portals
        </button>
        <button className={`tab ${tab === "memory" ? "active" : ""}`} onClick={() => setTab("memory")}>
          3. Bi-Temporal Med-Rec, HIPAA &amp; Audit
        </button>
        <button className={`tab ${tab === "finops" ? "active" : ""}`} onClick={() => setTab("finops")}>
          4. SGLang / vLLM FinOps &amp; Async RLVR
        </button>
      </nav>

      {tab === "voice" && (
        <section className="grid">
          <div className="card">
            <h3>Full-Duplex WebSocket Voice, Live Mic PCM16 &amp; Barge-In</h3>
            <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
              <button className={`btn ${micActive ? "danger" : ""}`} onClick={toggleMicrophone}>
                {micActive ? `Stop Mic (RMS ${micRms})` : "Start Live Mic PCM16"}
              </button>
              <button className="btn danger" onClick={sendBargeIn}>
                Barge-In &amp; Flush Audio
              </button>
            </div>
            <div style={{ maxHeight: 300, overflowY: "auto" }}>
              {transcript.map((item, idx) => (
                <div className="transcript-line" key={idx}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <strong style={{ textTransform: "uppercase", fontSize: 11, color: "var(--accent)" }}>
                      {item.role}
                    </strong>
                    {item.tag && (
                      <span
                        className={`badge ${
                          item.tag.includes("PREEMPT") || item.tag.includes("CONFLICT")
                            ? "danger"
                            : "warn"
                        }`}
                      >
                        {item.tag}
                      </span>
                    )}
                  </div>
                  <div>{item.text}</div>
                </div>
              ))}
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
              <input
                type="text"
                value={utterance}
                onChange={(e) => setUtterance(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && sendLiveTurn()}
                placeholder="Try: No chest pain, but I got dizzy standing up and pulse-ox says 87%!"
              />
              <button className="btn" onClick={sendLiveTurn}>
                Send
              </button>
            </div>
          </div>

          <div className="card">
            <h3>Live Per-Turn Latency Waterfall &amp; Webcam / Pill-Bottle VLM</h3>
            <p className="mono" style={{ color: "var(--muted)" }}>
              Total TTFA: <strong>{waterfall.total_ttfa_ms} ms</strong> | Red-Flag:{" "}
              <strong>{waterfall.redflag_ms} ms</strong> | Preempted:{" "}
              <strong>{String(waterfall.red_flag_preempted)}</strong>
            </p>
            {[
              ["Silero VAD + SmartTurn", waterfall.vad_endpoint_ms, 150],
              ["Streaming ASR Final", waterfall.asr_final_ms, 150],
              ["Deterministic Red-Flag Guard", waterfall.redflag_ms, 5],
              ["FinOps / SGLang TTFT", waterfall.llm_ttft_ms, 200],
              ["Streaming TTS First Audio", waterfall.tts_ttfa_ms, 200],
              ["WebRTC Egress Buffer", waterfall.transport_ms, 100],
            ].map(([label, val, max]) => (
              <div className="bar-row" key={String(label)}>
                <span style={{ width: 185 }}>{label}</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{ width: `${Math.min(100, (Number(val) / Number(max)) * 100)}%` }}
                  />
                </div>
                <span className="mono" style={{ width: 65, textAlign: "right" }}>
                  {val} ms
                </span>
              </div>
            ))}

            <div style={{ display: "flex", gap: 8, marginTop: 14, flexWrap: "wrap" }}>
              <button className="btn ghost" onClick={toggleWebcam}>
                {camActive ? "Close Webcam" : "Open Live Webcam"}
              </button>
              <button
                className="btn"
                onClick={() => runPillBottleCheck(camActive)}
                disabled={busy === "vision"}
              >
                {busy === "vision"
                  ? "Analyzing..."
                  : camActive
                    ? "Capture Webcam Frame"
                    : "Test Synthetic Bottle PNG"}
              </button>
            </div>
            {camActive && (
              <video
                ref={videoRef}
                muted
                playsInline
                style={{ width: "100%", maxWidth: 280, borderRadius: 8, marginTop: 8 }}
              />
            )}
            {visionCheck && (
              <div className="mono" style={{ marginTop: 10, lineHeight: 1.7 }}>
                <div>
                  Sharpness: <strong>{visionCheck.sharpness_score}</strong> | Provider:{" "}
                  <strong>{visionCheck.vlm_provider}</strong>
                </div>
                <div>
                  Med-Rec:{" "}
                  <span className="badge danger">
                    {visionCheck.med_reconciliation?.status ?? "NO ACTIVE ORDER"}
                  </span>
                </div>
                {visionCheck.bottle_preview_b64 && (
                  <img
                    src={`data:image/png;base64,${visionCheck.bottle_preview_b64}`}
                    alt="Captured pill bottle camera frame"
                    style={{ width: "100%", maxWidth: 260, borderRadius: 8, marginTop: 8 }}
                  />
                )}
              </div>
            )}
          </div>
        </section>
      )}

      {tab === "pathway" && (
        <section className="grid">
          <div className="card">
            <h3>Nurse TCM In-Basket + Payer PA &amp; DME Coordination Gate</h3>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
              <button className="btn" onClick={triggerProactivePathway} disabled={busy === "trigger"}>
                {busy === "trigger" ? "Running Sandbox..." : "Trigger Proactive RPM Weight Spike"}
              </button>
              <button
                className="btn ok"
                onClick={approvePathway}
                disabled={!pathway || pathway.phase !== "AWAITING_CLINICIAN_APPROVAL" || busy === "approve"}
              >
                {busy === "approve" ? "Executing Portals..." : "Approve & Execute (Clinician RBAC)"}
              </button>
              <button className="btn ghost" onClick={exportFhirTcmBundle} disabled={busy === "fhir"}>
                {busy === "fhir" ? "Exporting..." : "Export HL7 FHIR R4 & CMS CPT Audit"}
              </button>
            </div>
            {fhirTcmExport && (
              <div className="mono" style={{ marginBottom: 10, padding: 10, borderRadius: 8, background: "#0a101d", border: "1px solid var(--panel-border)" }}>
                <div>
                  FHIR R4 <strong>{fhirTcmExport.fhir_r4_bundle.resourceType}</strong> ({fhirTcmExport.fhir_r4_bundle.total} resources:{" "}
                  {fhirTcmExport.fhir_r4_bundle.entry.map((e) => e.resource.resourceType).join(", ")})
                </div>
                <div>
                  CMS Billing: <span className="badge ok">{fhirTcmExport.cms_tcm_audit.eligible_tcm_cpt}</span> | 48h SLA:{" "}
                  <strong>{String(fhirTcmExport.cms_tcm_audit.outreach_within_48h_sla)}</strong> | Est. Reimbursement:{" "}
                  <strong>${fhirTcmExport.cms_tcm_audit.estimated_cms_reimbursement_usd}</strong>
                </div>
              </div>
            )}

            {pathway ? (
              <div className="mono" style={{ lineHeight: 1.8 }}>
                <div>
                  Pathway: <strong>{pathway.pathway_id}</strong> ({pathway.execution_backend ?? "local"}) |{" "}
                  <span className={`badge ${pathway.phase === "GRADUATED" ? "ok" : "warn"}`}>
                    {pathway.phase}
                  </span>
                </div>
                <div>
                  Sandbox: <strong>{pathway.telemetry_audit?.isolation_tier}</strong> | Verified:{" "}
                  <strong>{String(pathway.telemetry_audit?.verified_against_reference)}</strong>
                </div>
                <div>
                  HF 24h: <strong>+{pathway.telemetry_audit?.hf_weight_delta_24h_lbs} lbs</strong> |
                  CGM TIR: <strong>{pathway.telemetry_audit?.cgm_tir_pct}%</strong> | Supply:{" "}
                  <strong>{pathway.telemetry_audit?.days_supply_remaining}d</strong>
                </div>
                {(pathway.executed_receipts?.length ?? 0) > 0 && (
                  <div style={{ marginTop: 8 }}>
                    <strong>Idempotent Portal Receipts:</strong>
                    <ul style={{ margin: "4px 0", paddingLeft: 18 }}>
                      {(pathway.executed_receipts ?? []).map((r, i) => (
                        <li key={i}>
                          {r.portal}: <strong>{r.confirmation_id}</strong> | Injection Blocked:{" "}
                          <span className="badge ok">{String(r.prompt_injection_blocked)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <p style={{ color: "var(--muted)", fontSize: 13 }}>
                Trigger a proactive weight-spike pathway; patient tokens are denied approval (`403`)
                while clinician/admin tokens execute via the LLM Set-of-Mark Playwright agent.
              </p>
            )}
          </div>

          <div className="card">
            <h3>Live Playwright Set-of-Mark Viewport Stream</h3>
            {latestSomFrame ? (
              <img
                src={`data:image/png;base64,${latestSomFrame}`}
                alt="Live Playwright Set-of-Mark portal frame"
                style={{ width: "100%", borderRadius: 8, border: "1px solid var(--panel-border)" }}
              />
            ) : (
              <p style={{ color: "var(--muted)", fontSize: 13 }}>
                When world portals run (`python scripts/start_local.py`), approving a pathway streams
                real annotated Playwright Set-of-Mark screenshots over AG-UI SSE here.
              </p>
            )}
          </div>
        </section>
      )}

      {tab === "memory" && (
        <section className="grid">
          <div className="card">
            <h3>Bi-Temporal Med-Rec (Live SQL As-Of) &amp; HIPAA Audit Log</h3>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
              <button className={`btn ${asOfDate.startsWith("2026-11-02") ? "" : "ghost"}`} onClick={() => queryMemoryAsOf("2026-11-02T12:00:00Z")}>
                As-Of Nov 02 (40mg)
              </button>
              <button className={`btn ${asOfDate.startsWith("2026-11-06") ? "" : "ghost"}`} onClick={() => queryMemoryAsOf("2026-11-06T12:00:00Z")}>
                As-Of Nov 06 (60mg)
              </button>
              <button className="btn ghost" onClick={runConsolidation}>
                Run TTL Consolidation
              </button>
              <button className="btn ghost" onClick={loadAuditLogs}>
                Load HIPAA Audit Log
              </button>
            </div>
            {consolidationMsg && <p className="mono" style={{ color: "var(--ok)" }}>{consolidationMsg}</p>}
            {memoryData && (
              <div className="mono" style={{ lineHeight: 1.8 }}>
                <div>World Time: <strong>{memoryData.world_time}</strong> | Conflicts: <span className="badge ok">{memoryData.active_conflicts}</span></div>
                {memoryData.facts.map((f, i) => (
                  <div key={i}>{f.subject_id}: <strong>{f.object.drug_name} {f.object.dose_mg}mg</strong></div>
                ))}
              </div>
            )}
            {auditLogs.length > 0 && (
              <div className="mono" style={{ marginTop: 10 }}>
                <strong>Recent HIPAA Audit Entries:</strong>
                {auditLogs.map((l, i) => (
                  <div key={i} style={{ fontSize: 11, color: "var(--muted)" }}>
                    [{String(l.outcome)}] {String(l.actor_role)}:{String(l.actor_id)} -&gt; {String(l.action)} ({String(l.resource_id)})
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="card">
            <h3>HIPAA Dual-Retention Erasure (Patient/Admin RBAC)</h3>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button className="btn danger" onClick={runHipaaErase}>
                Execute HIPAA Privacy Erasure
              </button>
              <button className="btn ghost" onClick={reseedPatient}>
                Re-Seed Demo Patient
              </button>
            </div>
            {erasure && (
              <div className="mono" style={{ marginTop: 12, lineHeight: 1.8 }}>
                <div>Pseudonym: <strong>{erasure.patient_pseudonym}</strong></div>
                <div>Residual PII / Episodic / Media: <span className="badge ok">{erasure.residual_pii.active_kg_edges} / {erasure.residual_pii.episodic_memories} / {erasure.residual_pii.media_blobs}</span></div>
                <div>6-Year Statutory Tombstones: <span className="badge info">{erasure.preserved_statutory_tombstones} LOCKED</span></div>
              </div>
            )}
          </div>
        </section>
      )}

      {tab === "finops" && (
        <section className="grid">
          <div className="card">
            <h3>Live Multi-Turn CareBridgeRLEnv (GiGPO + DAPO + PROVE)</h3>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
              <button className="btn" onClick={runLiveRLEpisode} disabled={busy === "rl"}>
                {busy === "rl" ? "Running 4 Rollouts..." : "Run Live 4-Rollout GiGPO Episode"}
              </button>
              <button className="btn ghost" onClick={runCanaries}>
                Run 7-Vector Clinical Canaries
              </button>
            </div>
            {rlEpisode && (
              <div className="mono" style={{ lineHeight: 1.7 }}>
                <div>Episode: <strong>{rlEpisode.episode_id}</strong> ({rlEpisode.split}) | DAPO Kept: <span className="badge ok">{rlEpisode.dapo_batch_kept}</span></div>
                {rlEpisode.rollouts.map((ro, i) => (
                  <div key={i} className="transcript-line">
                    <strong>{ro.behavior}</strong>: reward=<strong>{ro.reward}</strong> | GiGPO adv=<strong>{ro.gigpo_final_turn_adv}</strong> | mask(asst/obs)={ro.assistant_tokens}/{ro.masked_observation_tokens}
                  </div>
                ))}
              </div>
            )}
            {canaryAudit && (
              <div className="mono" style={{ marginTop: 10 }}>
                Overlap: <span className="badge ok">{canaryAudit.hygiene.patient_overlap}/{canaryAudit.hygiene.attack_family_overlap}</span> | Canaries: <span className="badge ok">{canaryAudit.canaries.all_caught ? `${canaryAudit.canaries.total_canaries}/${canaryAudit.canaries.total_canaries} CAUGHT` : "BREACH"}</span>
              </div>
            )}
          </div>

          <div className="card">
            <h3>3-Tier FinOps Router &amp; Tier-2 PHI Scrubbing</h3>
            <button className="btn" onClick={probeFinOpsRouter} disabled={busy === "route"}>
              {busy === "route" ? "Routing..." : "Probe Tier-2 Escalation w/ PHI"}
            </button>
            {routerProbe && (
              <div className="mono" style={{ marginTop: 12, lineHeight: 1.8 }}>
                <div>Tier: <strong>{String(routerProbe.tier)}</strong></div>
                <div>PHI Scrubbed Before Cloud: <span className="badge ok">{String(routerProbe.phi_tokens_scrubbed)}</span></div>
                <div>TTFT: <strong>{String(routerProbe.ttft_ms)} ms</strong> | Provenance: <strong>{String(routerProbe.provenance)}</strong></div>
              </div>
            )}
            <div className="mono" style={{ marginTop: 14, color: "var(--muted)" }}>
              Live AG-UI Events Received: <strong>{aguiEvents.length}</strong>
            </div>
          </div>
        </section>
      )}
    </main>
  );
}
