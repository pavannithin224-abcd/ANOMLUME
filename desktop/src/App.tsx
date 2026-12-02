import { useEffect, useRef, useState } from "react";
import {
  api,
  type Health,
  type IncidentSummary,
  type IncidentDetail,
  type Investigation,
  type RunStatus,
} from "./api";

/* ---------- Λ-peak logo ---------- */
function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 40 40">
      <polyline
        points="6,28 13,28 20,10 27,28 34,28"
        fill="none"
        stroke="#00d992"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="20" cy="10" r="2.6" fill="#00d992" />
    </svg>
  );
}

/* ---------- nav icons ---------- */
const ICONS: Record<string, React.ReactNode> = {
  command: (
    <svg viewBox="0 0 24 24">
      <rect x="3" y="3" width="7" height="7" rx="1" />
      <rect x="14" y="3" width="7" height="7" rx="1" />
      <rect x="3" y="14" width="7" height="7" rx="1" />
      <rect x="14" y="14" width="7" height="7" rx="1" />
    </svg>
  ),
  logs: (
    <svg viewBox="0 0 24 24">
      <line x1="8" y1="6" x2="21" y2="6" /><line x1="8" y1="12" x2="21" y2="12" />
      <line x1="8" y1="18" x2="21" y2="18" /><line x1="3" y1="6" x2="3.01" y2="6" />
      <line x1="3" y1="12" x2="3.01" y2="12" /><line x1="3" y1="18" x2="3.01" y2="18" />
    </svg>
  ),
  incidents: (
    <svg viewBox="0 0 24 24">
      <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
      <line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" />
    </svg>
  ),
  model: (
    <svg viewBox="0 0 24 24">
      <rect x="4" y="4" width="16" height="16" rx="2" />
      <path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2" />
      <rect x="9" y="9" width="6" height="6" rx="1" />
    </svg>
  ),
  kb: (
    <svg viewBox="0 0 24 24">
      <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
      <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
    </svg>
  ),
};

function NavItem({
  icon, label, active, disabled, onClick,
}: { icon: React.ReactNode; label: string; active?: boolean; disabled?: boolean; onClick?: () => void }) {
  return (
    <button className={`nav${active ? " on" : ""}`} disabled={disabled} onClick={onClick} title={label}>
      <span className="ic">{icon}</span>
      <span className="lab">{label}</span>
    </button>
  );
}

/* ---------- PULSE run signal ---------- */
function Signal({ incidents, threshold }: { incidents: IncidentSummary[]; threshold: number }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth, h = 140;
      c.width = w * dpr; c.height = h * dpr;
      const x = c.getContext("2d"); if (!x) return;
      x.setTransform(dpr, 0, 0, dpr, 0, 0);
      x.clearRect(0, 0, w, h);
      x.strokeStyle = "#141417"; x.lineWidth = 1;
      for (let i = 1; i < 5; i++) { x.beginPath(); x.moveTo((i * w) / 5, 0); x.lineTo((i * w) / 5, h); x.stroke(); }
      const base = h - 22;
      x.strokeStyle = "#26261f"; x.beginPath(); x.moveTo(0, base); x.lineTo(w, base); x.stroke();
      if (!incidents.length) {
        x.fillStyle = "#55555f"; x.font = "11px 'JetBrains Mono',monospace";
        x.fillText("no run analyzed yet — import a log to see the PULSE signal", 16, base - 40);
        return;
      }
      const N = Math.min(incidents.length, 260);
      const step = incidents.length / N;
      const maxScore = Math.max(...incidents.map((i) => i.score), threshold * 1.4 || 1);
      for (let k = 0; k < N; k++) {
        const inc = incidents[Math.floor(k * step)];
        const px = (k / (N - 1 || 1)) * (w - 8) + 4;
        const frac = Math.min(inc.score / maxScore, 1);
        const top = base - (10 + frac * (base - 16));
        const col = frac > 0.8 ? "#fb565b" : frac > 0.5 ? "#ffba00" : "#00d992";
        x.strokeStyle = col; x.lineWidth = frac > 0.8 ? 2 : 1.3; x.globalAlpha = frac > 0.8 ? 1 : 0.82;
        x.beginPath(); x.moveTo(px, base); x.lineTo(px, top); x.stroke();
        if (frac > 0.8) {
          x.fillStyle = col; x.globalAlpha = 0.95; x.beginPath(); x.arc(px, top, 2.2, 0, 7); x.fill();
          x.globalAlpha = 0.22; x.beginPath(); x.arc(px, top, 6, 0, 7); x.fill();
        }
        x.globalAlpha = 1;
      }
    };
    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [incidents, threshold]);
  return <canvas ref={ref} height={140} />;
}

/* ---------- reader (per-event normal/anomaly) ---------- */
function Reader({ detail }: { detail: IncidentDetail }) {
  const evs = [...detail.per_event].sort((a, b) => a.position - b.position);
  const maxNll = Math.max(...evs.map((e) => e.nll));
  const peakPos = evs.find((e) => e.nll === maxNll)?.position;
  return (
    <div className="reader">
      {evs.map((e) => {
        const bad = e.position === peakPos;
        const expected = e.topk && e.topk.length ? e.topk[0] : null;
        return (
          <div className={`lrow ${bad ? "bad" : "ok"}`} key={e.position}>
            <span className="mk">{bad ? "!" : "✓"}</span>
            <span className="evc">E{e.event_id ?? "?"}</span>
            <span className="muted" style={{ fontSize: 10 }}>step {e.position + 1}</span>
            <span className="nll">NLL {e.nll.toFixed(2)}</span>
            {bad && (
              <div className="callout">
                ▲ most surprising step — PULSE expected{" "}
                <b>E{expected ?? "?"}</b> but got <b>E{e.event_id ?? "?"}</b> (NLL {e.nll.toFixed(2)})
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

const DEFAULT_PATH = "/home/pavan/Projects/ANOMLUME/datasets/raw/HDFS.log";

export default function App() {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("anom.collapsed") === "1");
  const [health, setHealth] = useState<Health | null>(null);
  const [path, setPath] = useState(DEFAULT_PATH);
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [prog, setProg] = useState<RunStatus | null>(null);
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [stats, setStats] = useState<{ blocks: number; incidents: number; threshold: number } | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [detail, setDetail] = useState<IncidentDetail | null>(null);
  const [inv, setInv] = useState<Investigation | null>(null);

  useEffect(() => {
    const tick = () => api.health().then(setHealth).catch(() => setHealth(null));
    tick();
    const id = setInterval(tick, 5000);
    return () => clearInterval(id);
  }, []);
  useEffect(() => { localStorage.setItem("anom.collapsed", collapsed ? "1" : "0"); }, [collapsed]);

  async function ingestAndAnalyze() {
    setBusy(true); setIncidents([]); setDetail(null); setInv(null); setSel(null); setStats(null); setProg(null);
    try {
      setStatus("");
      const { run_id } = await api.run(path);
      // poll progress until done
      for (;;) {
        await new Promise((r) => setTimeout(r, 500));
        let st: RunStatus;
        try {
          st = await api.runStatus(run_id);
        } catch {
          continue; // transient; keep polling
        }
        setProg(st);
        if (st.done) {
          if (st.error) { setStatus(`Error: ${st.error}`); return; }
          if (st.job_id) {
            setJobId(st.job_id);
            const list = await api.incidents(st.job_id);
            setIncidents(list?.incidents ?? []);
            setStats({ blocks: st.n_blocks, incidents: st.n_incidents, threshold: st.threshold ?? 0 });
          }
          setStatus("");
          return;
        }
      }
    } catch (e) {
      setStatus(`Error: ${e}`);
    } finally {
      setBusy(false);
    }
  }

  async function openIncident(s: IncidentSummary) {
    if (!jobId) return;
    setSel(s.block_id); setInv(null); setDetail(null);
    try {
      const d = await api.incident(jobId, s.block_id);
      setDetail(d);
      const i = await api.investigate(
        `Block ${s.block_id} flagged anomalous by PULSE (score ${s.score.toFixed(1)}).`,
        "anomalous block event sequence root cause",
      );
      setInv(i);
    } catch (e) {
      setStatus(`Investigation error: ${e}`);
    }
  }

  const rate = stats && stats.blocks ? ((stats.incidents / stats.blocks) * 100).toFixed(2) : null;

  return (
    <div className={`app${collapsed ? " collapsed" : ""}`}>
      {/* RAIL */}
      <aside className="side">
        <div className="brand">
          <Logo />
          <span className="wd">ANOM<span className="lit">LUME</span></span>
        </div>
        <div className="navsec">Workspace</div>
        <nav>
          <NavItem icon={ICONS.command} label="Command Center" active />
          <NavItem icon={ICONS.logs} label="Log Explorer" disabled />
          <NavItem icon={ICONS.incidents} label="Incidents" disabled />
        </nav>
        <div className="navsec">Models</div>
        <nav>
          <NavItem icon={ICONS.model} label="Model Lab" disabled />
          <NavItem icon={ICONS.kb} label="Knowledge Base" disabled />
        </nav>
        <div className="foot">
          <div className="fitem"><span className="d">PULSE</span> · LSTM h64_l2<br /><span className="sub">detector · trained</span></div>
          <div className="fitem" style={{ marginTop: 8 }}><span className="d">Grounded Investigator</span><br /><span className="sub">Qwen2.5-1.5B · local</span></div>
        </div>
      </aside>

      {/* MAIN */}
      <div className="main">
        <div className="top">
          <button className="burger" onClick={() => setCollapsed((v) => !v)} title="Toggle sidebar">
            <svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></svg>
          </button>
          <span className="ti">Command Center</span>
          <span className="mono">{jobId ? `job ${jobId.slice(0, 6)}` : "no job"}{stats ? ` · ${stats.blocks.toLocaleString()} blocks` : ""}</span>
          <div className="health">
            <span className="p"><span className={`dot${health?.detector ? " ok" : ""}`} />PULSE</span>
            <span className="p"><span className={`dot${health?.retrieval ? " ok" : ""}`} />retrieval</span>
            <span className="p"><span className={`dot${health?.llm ? " ok" : ""}`} />investigator</span>
          </div>
        </div>

        <div className="content">
          {/* import */}
          <div className="import">
            <span className="tag">Import</span>
            <input className="path" value={path} onChange={(e) => setPath(e.target.value)} spellCheck={false} />
            <button className="btn go" onClick={ingestAndAnalyze} disabled={busy}>Ingest &amp; Analyze</button>
          </div>
          {(busy || status) && (() => {
            const phase = prog?.phase;
            const frac = prog && prog.lines_est ? Math.min(prog.lines / prog.lines_est, 0.98) : 0;
            const isErr = status.startsWith("Error");
            let label = status || "Working…";
            let right = "";
            let indet = false;
            if (!status) {
              if (phase === "ingesting") {
                label = `Ingesting & parsing — ${prog!.lines.toLocaleString()} lines${prog!.lines_est ? ` / ~${prog!.lines_est.toLocaleString()}` : ""}`;
                right = prog!.lines_est ? `${Math.round(frac * 100)}%` : "";
              } else if (phase === "analyzing") {
                label = `Analyzing ${prog!.n_blocks.toLocaleString()} blocks with PULSE…`; indet = true;
              } else { label = "Starting…"; indet = true; }
            }
            const width = isErr ? "100%" : phase === "ingesting" ? `${frac * 100}%` : "100%";
            return (
              <div className="prog">
                <div className="lab"><span>{label}</span><span>{right}</span></div>
                <div className="track">
                  <div className={`fill${indet && !isErr ? " indet" : ""}`}
                    style={indet && !isErr ? undefined : { width, background: isErr ? "var(--bad)" : undefined }} />
                </div>
              </div>
            );
          })()}

          {/* signal hero */}
          <div className="signal">
            <div className="sh">
              <div className="t">Run signal <span>PULSE anomaly score — each spike is a flagged block</span></div>
              <div className="stats">
                <span><b>{stats ? stats.blocks.toLocaleString() : "—"}</b> blocks</span>
                <span><b className="amb">{stats ? stats.incidents.toLocaleString() : "—"}</b> incidents</span>
                <span><b className="ac">{rate ? `${rate}%` : "—"}</b> rate</span>
                <span>thr <b>{stats ? stats.threshold.toFixed(2) : "—"}</b></span>
              </div>
            </div>
            <Signal incidents={incidents} threshold={stats?.threshold ?? 0} />
            <div className="axis"><span>first</span><span /><span>incidents (by score)</span><span /><span>last</span></div>
          </div>

          {/* master-detail */}
          <div className="md">
            <div className="box">
              <h2>Top incidents <span>by PULSE score</span></h2>
              {incidents.length ? (
                <div className="tablewrap">
                  <table>
                    <thead><tr><th>Block</th><th>Score</th><th>Ev</th></tr></thead>
                    <tbody>
                      {incidents.slice(0, 500).map((s) => {
                        const frac = stats ? Math.min(s.score / (stats.threshold * 2.2 || 15), 1) : 0.5;
                        const col = frac > 0.8 ? "#fb565b" : "#ffba00";
                        return (
                          <tr key={s.block_id} className={sel === s.block_id ? "sel" : ""} onClick={() => openIncident(s)}>
                            <td className="bid">{s.block_id.length > 18 ? s.block_id.slice(0, 17) + "…" : s.block_id}</td>
                            <td><span className="bar" style={{ width: 16 + frac * 28, background: col }} /><span className="score">{s.score.toFixed(1)}</span></td>
                            <td>{s.n_events}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty">No incidents yet. Import a log and click <b>Ingest &amp; Analyze</b>.</div>
              )}
            </div>

            <div className="box">
              <h2>Grounded Investigator <span>evidence-grounded · cite-or-abstain</span></h2>
              {!detail ? (
                <div className="empty">Select an incident to investigate.</div>
              ) : (
                <div className="inv">
                  <div className="verdict">
                    <div className="vico">!</div>
                    <div>
                      <div className="vt">Anomaly — the normal pattern broke</div>
                      <div className="vs">
                        PULSE flagged an unexpected step in this block.{" "}
                        <span className="m">{detail.block_id} · score {detail.score.toFixed(2)} · {detail.n_events} events</span>
                      </div>
                    </div>
                  </div>

                  <div>
                    <div className="seclab">Event sequence — read top to bottom</div>
                    <div className="legend">
                      <span><i style={{ background: "#00d992" }} />normal (expected)</span>
                      <span><i style={{ background: "#fb565b" }} />anomaly (unexpected)</span>
                    </div>
                    <Reader detail={detail} />
                  </div>

                  <div>
                    <div className="seclab">Grounded explanation</div>
                    {!inv ? (
                      <p className="muted">Investigating… (local model, a few seconds)</p>
                    ) : inv.abstained ? (
                      <div className="abstain">
                        <b>Abstained.</b> {inv.reason ?? "Evidence too weak to ground an answer."} The investigator refuses to guess rather than fabricate a cause.
                      </div>
                    ) : (
                      <div className="plain">
                        {inv.claims.map((c, i) => (
                          <div key={i} style={{ marginTop: i ? 10 : 0 }}>
                            <p>{c.text}</p>
                            {c.citations.map((ci, j) => (
                              <div className="cite" key={j}>“{ci.quote}” <b>[{ci.chunk_id}]</b></div>
                            ))}
                          </div>
                        ))}
                        {inv.rejected_citations > 0 && (
                          <p className="muted" style={{ marginTop: 10 }}>{inv.rejected_citations} unverifiable citation(s) rejected by the verifier.</p>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
