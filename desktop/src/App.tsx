import { useEffect, useState } from "react";
import {
  api,
  type Health,
  type IncidentSummary,
  type IncidentDetail,
  type Investigation,
} from "./api";

function Dot({ ok }: { ok: boolean }) {
  return (
    <span className={`inline-block h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-rose-500"}`} />
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [path, setPath] = useState("/home/pavan/Projects/ANOMLUME/datasets/raw/HDFS.log");
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("");
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [detail, setDetail] = useState<IncidentDetail | null>(null);
  const [inv, setInv] = useState<Investigation | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const tick = () => api.health().then(setHealth).catch(() => setHealth(null));
    tick();
    const id = setInterval(tick, 5000);
    return () => clearInterval(id);
  }, []);

  async function run<T>(label: string, fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(true);
    setStatus(label + "…");
    try {
      const r = await fn();
      setStatus(label + " ✓");
      return r;
    } catch (e) {
      setStatus(`${label} failed: ${e}`);
    } finally {
      setBusy(false);
    }
  }

  async function ingestAndAnalyze() {
    const ing = await run("Ingesting", () => api.ingest(path));
    if (!ing?.job_id) return;
    setJobId(ing.job_id);
    const an = await run(`Analyzing ${ing.n_blocks} blocks`, () => api.analyze(ing.job_id!));
    if (!an) return;
    const list = await run("Loading incidents", () => api.incidents(ing.job_id!));
    setIncidents(list?.incidents ?? []);
    setStatus(
      `${an.n_incidents} incidents / ${an.n_blocks} blocks (threshold ${an.threshold.toFixed(2)})`,
    );
  }

  async function openIncident(s: IncidentSummary) {
    if (!jobId) return;
    setInv(null);
    const d = await run(`Incident ${s.block_id}`, () => api.incident(jobId, s.block_id));
    setDetail(d ?? null);
    const i = await run("Investigating", () =>
      api.investigate(
        `Block ${s.block_id} flagged anomalous (score ${s.score.toFixed(1)}).`,
        "anomalous block event sequence investigation",
      ),
    );
    setInv(i ?? null);
  }

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-200 font-sans">
      <header className="flex items-center justify-between border-b border-neutral-800 px-6 py-3">
        <div className="flex items-center gap-3">
          <span className="text-lg font-semibold tracking-tight text-neutral-100">ANOMLUME</span>
          <span className="text-xs text-neutral-500">Local Log Intelligence</span>
        </div>
        <div className="flex items-center gap-4 text-xs text-neutral-400">
          {health ? (
            <>
              <span className="flex items-center gap-1"><Dot ok={health.detector} /> detector</span>
              <span className="flex items-center gap-1"><Dot ok={health.retrieval} /> retrieval</span>
              <span className="flex items-center gap-1"><Dot ok={health.llm} /> llm</span>
            </>
          ) : (
            <span className="flex items-center gap-1"><Dot ok={false} /> backend offline</span>
          )}
        </div>
      </header>

      <main className="grid grid-cols-[360px_1fr]">
        <section className="border-r border-neutral-800 p-5">
          <h2 className="mb-2 text-sm font-medium text-neutral-300">Import log</h2>
          <input
            value={path}
            onChange={(e) => setPath(e.target.value)}
            className="w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5 text-xs text-neutral-200 outline-none focus:border-neutral-500"
          />
          <button
            onClick={ingestAndAnalyze}
            disabled={busy}
            className="mt-3 w-full rounded bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            Ingest &amp; Analyze
          </button>
          <p className="mt-2 min-h-4 text-xs text-neutral-500">{status}</p>

          <h2 className="mb-2 mt-5 text-sm font-medium text-neutral-300">
            Incidents {incidents.length ? `(${incidents.length})` : ""}
          </h2>
          <div className="max-h-[60vh] space-y-1 overflow-auto">
            {incidents.map((s) => (
              <button
                key={s.block_id}
                onClick={() => openIncident(s)}
                className={`w-full rounded border px-2 py-1.5 text-left text-xs ${
                  detail?.block_id === s.block_id
                    ? "border-emerald-600 bg-neutral-900"
                    : "border-neutral-800 hover:border-neutral-600"
                }`}
              >
                <div className="flex justify-between">
                  <span className="truncate font-mono text-neutral-300">{s.block_id}</span>
                  <span className="ml-2 text-amber-400">{s.score.toFixed(1)}</span>
                </div>
                <span className="text-neutral-500">{s.n_events} events</span>
              </button>
            ))}
          </div>
        </section>

        <section className="p-5">
          {!detail ? (
            <p className="text-sm text-neutral-500">Select an incident to investigate.</p>
          ) : (
            <div className="space-y-5">
              <div>
                <h2 className="font-mono text-sm text-neutral-100">{detail.block_id}</h2>
                <p className="text-xs text-neutral-500">
                  anomaly score {detail.score.toFixed(2)} · {detail.n_events} events
                </p>
              </div>

              <div>
                <h3 className="mb-1 text-xs font-medium uppercase tracking-wide text-neutral-400">
                  Per-event surprise (NLL)
                </h3>
                <div className="flex flex-wrap gap-1">
                  {detail.per_event.map((e) => {
                    const hot = Math.min(e.nll / 15, 1);
                    return (
                      <div
                        key={e.position}
                        title={`event ${e.event_id} · NLL ${e.nll.toFixed(2)}`}
                        className="flex h-9 w-9 items-center justify-center rounded font-mono text-[10px]"
                        style={{
                          backgroundColor: `rgba(244,63,94,${hot})`,
                          border: "1px solid rgb(38,38,38)",
                        }}
                      >
                        {e.event_id ?? "?"}
                      </div>
                    );
                  })}
                </div>
              </div>

              <div>
                <h3 className="mb-1 text-xs font-medium uppercase tracking-wide text-neutral-400">
                  AI investigation (evidence-grounded)
                </h3>
                {!inv ? (
                  <p className="text-xs text-neutral-500">investigating…</p>
                ) : inv.abstained ? (
                  <p className="rounded border border-amber-800 bg-amber-950/40 px-3 py-2 text-xs text-amber-300">
                    Abstained ({inv.reason}). No grounded explanation — the system refuses to guess.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {inv.claims.map((c, i) => (
                      <div key={i} className="rounded border border-neutral-800 bg-neutral-900 p-3">
                        <p className="text-sm text-neutral-200">{c.text}</p>
                        {c.citations.map((ci, j) => (
                          <p
                            key={j}
                            className="mt-1 border-l-2 border-emerald-700 pl-2 text-xs text-neutral-400"
                          >
                            “{ci.quote}” <span className="text-neutral-600">[{ci.chunk_id}]</span>
                          </p>
                        ))}
                      </div>
                    ))}
                    {inv.rejected_citations > 0 && (
                      <p className="text-xs text-neutral-600">
                        {inv.rejected_citations} unverifiable citation(s) rejected by the verifier.
                      </p>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
