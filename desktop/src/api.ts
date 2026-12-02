// Typed client for the ANOMLUME local backend (FastAPI over localhost).
// Plain fetch; the backend enables CORS so this works both in a normal browser (dev at :1420)
// and inside the Tauri webview.

const BASE = "http://127.0.0.1:8000";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

export interface Health {
  status: string;
  detector: boolean;
  retrieval: boolean;
  llm: boolean;
}

export interface IngestResult {
  job_id: string | null;
  n_blocks: number;
  n_lines: number;
  error?: string;
}

export interface AnalyzeResult {
  job_id: string;
  n_incidents: number;
  n_blocks?: number;
  threshold: number;
  error?: string;
}

export interface IncidentSummary {
  block_id: string;
  score: number;
  n_events: number;
}

export interface PerEvent {
  position: number;
  event_id: number | null;
  nll: number;
  topk: number[];
}

export interface IncidentDetail {
  block_id: string;
  score: number;
  n_events: number;
  per_event: PerEvent[];
}

export interface Claim {
  text: string;
  supported: boolean;
  citations: { chunk_id: string; quote: string }[];
}

export interface Investigation {
  abstained: boolean;
  reason: string | null;
  top_relevance?: number;
  rejected_citations: number;
  claims: Claim[];
  passages?: { chunk_id: string; doc_id: string; section: string }[];
}

export interface RunStatus {
  run_id: string;
  phase: "starting" | "ingesting" | "analyzing" | "done" | "error";
  lines: number;
  lines_est: number;
  n_blocks: number;
  n_incidents: number;
  threshold: number | null;
  job_id: string | null;
  done: boolean;
  error: string | null;
}

export const api = {
  health: () => req<Health>("/health"),
  run: (path: string) =>
    req<{ run_id: string }>("/run", { method: "POST", body: JSON.stringify({ path }) }),
  runStatus: (run_id: string) =>
    req<RunStatus>(`/run/status?run_id=${encodeURIComponent(run_id)}`),
  ingest: (path: string) =>
    req<IngestResult>("/ingest", { method: "POST", body: JSON.stringify({ path }) }),
  analyze: (job_id: string) =>
    req<AnalyzeResult>("/analyze", { method: "POST", body: JSON.stringify({ job_id }) }),
  incidents: (job_id: string) =>
    req<{ incidents: IncidentSummary[] }>(`/incidents?job_id=${encodeURIComponent(job_id)}`),
  incident: (job_id: string, block_id: string) =>
    req<IncidentDetail>(
      `/incidents/${encodeURIComponent(block_id)}?job_id=${encodeURIComponent(job_id)}`,
    ),
  investigate: (incident: string, query: string) =>
    req<Investigation>("/investigate", {
      method: "POST",
      body: JSON.stringify({ incident, query }),
    }),
};
