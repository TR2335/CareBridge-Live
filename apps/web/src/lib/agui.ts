export interface LatencyWaterfall {
  turn_id: string;
  mode: string;
  vad_endpoint_ms: number;
  asr_final_ms: number;
  redflag_ms: number;
  llm_ttft_ms: number;
  tts_ttfa_ms: number;
  transport_ms: number;
  total_ttfa_ms: number;
  red_flag_preempted: boolean;
  barge_in_cutoff_ms: number | null;
}

export interface AGUIEvent {
  type:
    | "RUN_STARTED"
    | "TEXT_MESSAGE_CONTENT"
    | "TOOL_CALL_START"
    | "TOOL_CALL_END"
    | "STATE_SNAPSHOT"
    | "CUSTOM"
    | "RUN_FINISHED";
  threadId: string;
  timestamp: string;
  role?: string;
  delta?: string;
  name?: string;
  value?: Record<string, unknown>;
  snapshot?: Record<string, unknown>;
}

export function subscribeAGUI(
  voiceBaseUrl: string,
  threadId: string,
  onEvent: (evt: AGUIEvent) => void,
  onStatus: (status: "connected" | "offline") => void,
  authToken?: string,
): () => void {
  const qs = authToken ? `?token=${encodeURIComponent(authToken)}` : "";
  const url = `${voiceBaseUrl.replace(/\/$/, "")}/ag-ui/stream/${encodeURIComponent(threadId)}${qs}`;
  const es = new EventSource(url);
  es.onopen = () => onStatus("connected");
  es.onerror = () => onStatus("offline");
  es.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data) as AGUIEvent;
      onEvent(parsed);
    } catch {
      // Ignore malformed SSE heartbeats
    }
  };
  return () => es.close();
}
