import { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type Health,
  type IncidentSummary,
  type IncidentDetail,
  type Investigation,
  type RunStatus,
} from "./api";
import LogExplorer from "./views/LogExplorer";
import ModelLab from "./views/ModelLab";
import KnowledgeBase from "./views/KnowledgeBase";
import Settings from "./views/Settings";

type View = "command" | "logs" | "incidents" | "model" | "kb" | "settings";

/* ---------- Λ-peak logo ---------- */
function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 40 40">
      <polyline points="6,28 13,28 20,10 27,28 34,28" fill="none" stroke="#00d992" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="20" cy="10" r="2.6" fill="#00d992" />
    </svg>
  );
}

const ICONS: Record<string, React.ReactNode> = {
  command: (<svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></svg>),
  logs: (<svg viewBox="0 0 24 24"><line x1="8" y1="6" x2="21" y2="6" /><line x1="8" y1="12" x2="21" y2="12" /><line x1="8" y1="18" x2="21" y2="18" /><line x1="3" y1="6" x2="3.01" y2="6" /><line x1="3" y1="12" x2="3.01" y2="12" /><line x1="3" y1="18" x2="3.01" y2="18" /></svg>),
  incidents: (<svg viewBox="0 0 24 24"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" /></svg>),
  model: (<svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2" /><rect x="9" y="9" width="6" height="6" rx="1" /></svg>),
  kb: (<svg viewBox="0 0 24 24"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" /><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" /></svg>),
  settings: (<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" /></svg>),
};

function NavItem({ icon, label, active, onClick }: { icon: React.ReactNode; label: string; active: boolean; onClick: () => void }) {
  return (
    <button className={`nav${active ? " on" : ""}`} onClick={onClick} title={label}>
      <span className="ic">{icon}</span>
      <span className="lab">{label}</span>
    </button>
  );
}

/* ---------- PULSE run signal ---------- */
function Signal({ incidents, threshold }: { incidents: IncidentSummary[]; threshold: number }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = 140;
      c.width = w * dpr; c.height = h * dpr;
      const x = c.getContext("2d"); if (!x) return;
      x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, w, h);
      x.strokeStyle = "#141417"; x.lineWidth = 1;
      for (let i = 1; i < 5; i++) { x.beginPath(); x.moveTo((i * w) / 5, 0); x.lineTo((i * w) / 5, h); x.stroke(); }
      const base = h - 22;
      x.strokeStyle = "#26261f"; x.beginPath(); x.moveTo(0, base); x.lineTo(w, base); x.stroke();
      if (!incidents.length) {
        x.fillStyle = "#55555f"; x.font = "11px 'JetBrains Mono',monospace";
        x.fillText("no run analyzed yet — import a log to see the PULSE signal", 16, base - 40);
        return;
      }
      const N = Math.min(incidents.length, 260), step = incidents.length / N;
      const maxScore = Math.max(...incidents.map((i) => i.score), threshold * 1.4 || 1);
      for (let k = 0; k < N; k++) {
        const inc = incidents[Math.floor(k * step)];
        const px = (k / (N - 1 || 1)) * (w - 8) + 4;
        const frac = Math.min(inc.score / maxScore, 1);
        const top = base - (10 + frac * (base - 16));
        const col = frac > 0.8 ? "#fb565b" : frac > 0.5 ? "#ffba00" : "#00d992";
        x.strokeStyle = col; x.lineWidth = frac > 0.8 ? 2 : 1.3; x.globalAlpha = frac > 0.8 ? 1 : 0.82;
        x.beginPath(); x.moveTo(px, base); x.lineTo(px, top); x.stroke();
        if (frac > 0.8) { x.fillStyle = col; x.globalAlpha = 0.95; x.beginPath(); x.arc(px, top, 2.2, 0, 7); x.fill(); x.globalAlpha = 0.22; x.beginPath(); x.arc(px, top, 6, 0, 7); x.fill(); }
        x.globalAlpha = 1;
      }
    };
    draw(); window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [incidents, threshold]);
  return <canvas ref={ref} height={140} />;
}

/* ---------- reader ---------- */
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
            {bad && (<div className="callout">▲ most surprising step — PULSE expected <b>E{expected ?? "?"}</b> but got <b>E{e.event_id ?? "?"}</b> (NLL {e.nll.toFixed(2)})</div>)}
          </div>
        );
      })}
    </div>
  );
}

/* ---------- shared investigator panel ---------- */
function Investigator({ detail, inv }: { detail: IncidentDetail | null; inv: Investigation | null }) {
  if (!detail) return <div className="empty">Select an incident to investigate.</div>;
  return (
    <div className="inv">
      <div className="verdict">
        <div className="vico">!</div>
        <div>
          <div className="vt">Anomaly — the normal pattern broke</div>
          <div className="vs">PULSE flagged an unexpected step in this block. <span className="m">{detail.block_id} · score {detail.score.toFixed(2)} · {detail.n_events} events</span></div>
        </div>
      </div>
      <div>
        <div className="seclab">Event sequence — read top to bottom</div>
        <div className="legend"><span><i style={{ background: "#00d992" }} />normal (expected)</span><span><i style={{ background: "#fb565b" }} />anomaly (unexpected)</span></div>
        <Reader detail={detail} />
      </div>
      <div>
        <div className="seclab">Grounded explanation</div>
        {!inv ? (
          <p className="muted">Investigating… (local model, a few seconds)</p>
        ) : inv.abstained ? (
          <div className="abstain"><b>Abstained.</b> {inv.reason ?? "Evidence too weak to ground an answer."} The investigator refuses to guess rather than fabricate a cause.</div>
        ) : (
          <div className="plain">
            {inv.claims.map((c, i) => (
              <div key={i} style={{ marginTop: i ? 10 : 0 }}>
                <p>{c.text}</p>
                {c.citations.map((ci, j) => (<div className="cite" key={j}>“{ci.quote}” <b>[{ci.chunk_id}]</b></div>))}
              </div>
            ))}
            {inv.rejected_citations > 0 && (<p className="muted" style={{ marginTop: 10 }}>{inv.rejected_citations} unverifiable citation(s) rejected by the verifier.</p>)}
          </div>
        )}
      </div>
    </div>
  );
}

/* ---------- incident table (compact or full) ---------- */
function IncidentTable({ rows, sel, onOpen, threshold, full }: {
  rows: IncidentSummary[]; sel: string | null; onOpen: (s: IncidentSummary) => void; threshold: number; full?: boolean;
}) {
  const [q, setQ] = useState("");
  const [sortEv, setSortEv] = useState(false);
  const view = useMemo(() => {
    let r = rows;
    if (q) r = r.filter((x) => x.block_id.toLowerCase().includes(q.toLowerCase()));
    r = [...r].sort((a, b) => (sortEv ? b.n_events - a.n_events : b.score - a.score));
    return full ? r : r.slice(0, 500);
  }, [rows, q, sortEv, full]);
  return (
    <>
      {full && (
        <div className="logtool" style={{ marginBottom: 0, borderRadius: "11px 11px 0 0", borderBottom: "none" }}>
          <input className="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="filter by block id…" spellCheck={false} />
          <button className="pbtn" onClick={() => setSortEv((v) => !v)}>sort: {sortEv ? "events" : "score"}</button>
          <span className="muted" style={{ fontSize: 11 }}>{view.length.toLocaleString()} shown</span>
        </div>
      )}
      <div className="tablewrap" style={full ? { maxHeight: "70vh" } : undefined}>
        <table>
          <thead><tr><th>Block</th><th>Score</th><th>Ev</th></tr></thead>
          <tbody>
            {view.map((s) => {
              const frac = Math.min(s.score / (threshold * 2.2 || 15), 1);
              const col = frac > 0.8 ? "#fb565b" : "#ffba00";
              return (
                <tr key={s.block_id} className={sel === s.block_id ? "sel" : ""} onClick={() => onOpen(s)}>
                  <td className="bid">{s.block_id.length > 20 ? s.block_id.slice(0, 19) + "…" : s.block_id}</td>
                  <td><span className="bar" style={{ width: 16 + frac * 28, background: col }} /><span className="score">{s.score.toFixed(1)}</span></td>
                  <td>{s.n_events}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}

const DEFAULT_PATH = "/home/pavan/Projects/ANOMLUME/datasets/raw/HDFS.log";
const TITLES: Record<View, string> = { command: "Command Center", logs: "Log Explorer", incidents: "Incidents", model: "Model Lab", kb: "Knowledge Base", settings: "Settings" };

export default function App() {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("anom.collapsed") === "1");
  const [view, setView] = useState<View>("command");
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

  const [booted, setBooted] = useState(false);
  const [bootWait, setBootWait] = useState(0);
  useEffect(() => {
    const t0 = Date.now();
    const tick = () =>
      api.health()
        .then((h) => { setHealth(h); setBooted(true); })
        .catch(() => { setHealth(null); setBootWait(Math.round((Date.now() - t0) / 1000)); });
    tick();
    const id = setInterval(tick, booted ? 5000 : 1500);
    return () => clearInterval(id);
  }, [booted]);
  useEffect(() => { localStorage.setItem("anom.collapsed", collapsed ? "1" : "0"); }, [collapsed]);

  async function ingestAndAnalyze() {
    setBusy(true); setIncidents([]); setDetail(null); setInv(null); setSel(null); setStats(null); setProg(null);
    try {
      setStatus("");
      const { run_id } = await api.run(path);
      for (;;) {
        await new Promise((r) => setTimeout(r, 500));
        let st: RunStatus;
        try { st = await api.runStatus(run_id); } catch { continue; }
        setProg(st);
        if (st.done) {
          if (st.error) { setStatus(`Error: ${st.error}`); return; }
          if (st.job_id) {
            setJobId(st.job_id);
            const list = await api.incidents(st.job_id);
            setIncidents(list?.incidents ?? []);
            setStats({ blocks: st.n_blocks, incidents: st.n_incidents, threshold: st.threshold ?? 0 });
          }
          setStatus(""); return;
        }
      }
    } catch (e) { setStatus(`Error: ${e}`); } finally { setBusy(false); }
  }

  async function openIncident(s: IncidentSummary) {
    if (!jobId) return;
    setSel(s.block_id); setInv(null); setDetail(null);
    if (view === "incidents") { /* stay */ } // detail shows in same view
    try {
      const d = await api.incident(jobId, s.block_id);
      setDetail(d);
      const i = await api.investigate(`Block ${s.block_id} flagged anomalous by PULSE (score ${s.score.toFixed(1)}).`, "anomalous block event sequence root cause");
      setInv(i);
    } catch (e) { setStatus(`Investigation error: ${e}`); }
  }

  const rate = stats && stats.blocks ? ((stats.incidents / stats.blocks) * 100).toFixed(2) : null;

  return (
    <div className={`app${collapsed ? " collapsed" : ""}`}>
      {!booted && (
        <div className="boot">
          <div className="bootcard">
            <svg width={40} height={40} viewBox="0 0 40 40" style={{ marginBottom: 14 }}>
              <polyline points="6,28 13,28 20,10 27,28 34,28" fill="none" stroke="#00d992" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx="20" cy="10" r="2.6" fill="#00d992" />
            </svg>
            <div className="bspin" />
            <div className="bt">{bootWait > 25 ? "Backend is taking longer than usual…" : "Starting local engine…"}</div>
            <div className="bs">{bootWait > 25 ? "First launch loads the model — if this persists, check that the ANOMLUME backend can bind 127.0.0.1:8000." : "Loading PULSE detector and retrieval index. First launch can take a few seconds."}</div>
          </div>
        </div>
      )}
      <aside className="side">
        <div className="brand"><Logo /><span className="wd">ANOM<span className="lit">LUME</span></span></div>
        <div className="navsec">Workspace</div>
        <nav>
          <NavItem icon={ICONS.command} label="Command Center" active={view === "command"} onClick={() => setView("command")} />
          <NavItem icon={ICONS.logs} label="Log Explorer" active={view === "logs"} onClick={() => setView("logs")} />
          <NavItem icon={ICONS.incidents} label="Incidents" active={view === "incidents"} onClick={() => setView("incidents")} />
        </nav>
        <div className="navsec">Models</div>
        <nav>
          <NavItem icon={ICONS.model} label="Model Lab" active={view === "model"} onClick={() => setView("model")} />
          <NavItem icon={ICONS.kb} label="Knowledge Base" active={view === "kb"} onClick={() => setView("kb")} />
          <NavItem icon={ICONS.settings} label="Settings" active={view === "settings"} onClick={() => setView("settings")} />
        </nav>
        <div className="foot">
          <div className="fitem"><span className="d">PULSE</span> · LSTM h64_l2<br /><span className="sub">detector · trained</span></div>
          <div className="fitem" style={{ marginTop: 8 }}><span className="d">Grounded Investigator</span><br /><span className="sub">Qwen2.5-1.5B · local</span></div>
        </div>
      </aside>

      <div className="main">
        <div className="top">
          <button className="burger" onClick={() => setCollapsed((v) => !v)} title="Toggle sidebar">
            <svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></svg>
          </button>
          <span className="ti">{TITLES[view]}</span>
          <span className="mono">{jobId ? `job ${jobId.slice(0, 6)}` : "no job"}{stats ? ` · ${stats.blocks.toLocaleString()} blocks` : ""}</span>
          <div className="health">
            <span className="p"><span className={`dot${health?.detector ? " ok" : ""}`} />PULSE</span>
            <span className="p"><span className={`dot${health?.retrieval ? " ok" : ""}`} />retrieval</span>
            <span className="p"><span className={`dot${health?.llm ? " ok" : ""}`} />investigator</span>
          </div>
        </div>

        {view === "command" && (
          <div className="content">
            <div className="import">
              <span className="tag">Import</span>
              <input className="path" value={path} onChange={(e) => setPath(e.target.value)} spellCheck={false} />
              <button className="btn go" onClick={ingestAndAnalyze} disabled={busy}>Ingest &amp; Analyze</button>
            </div>
            {(busy || status) && (() => {
              const phase = prog?.phase;
              const frac = prog && prog.lines_est ? Math.min(prog.lines / prog.lines_est, 0.98) : 0;
              const isErr = status.startsWith("Error");
              let label = status || "Working…"; let right = ""; let indet = false;
              if (!status) {
                if (phase === "ingesting") { label = `Ingesting & parsing — ${prog!.lines.toLocaleString()} lines${prog!.lines_est ? ` / ~${prog!.lines_est.toLocaleString()}` : ""}`; right = prog!.lines_est ? `${Math.round(frac * 100)}%` : ""; }
                else if (phase === "analyzing") { label = `Analyzing ${prog!.n_blocks.toLocaleString()} blocks with PULSE…`; indet = true; }
                else { label = "Starting…"; indet = true; }
              }
              const width = isErr ? "100%" : phase === "ingesting" ? `${frac * 100}%` : "100%";
              return (
                <div className="prog">
                  <div className="lab"><span>{label}</span><span>{right}</span></div>
                  <div className="track"><div className={`fill${indet && !isErr ? " indet" : ""}`} style={indet && !isErr ? undefined : { width, background: isErr ? "var(--bad)" : undefined }} /></div>
                </div>
              );
            })()}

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

            <div className="md">
              <div className="box">
                <h2>Top incidents <span>by PULSE score</span></h2>
                {incidents.length ? <IncidentTable rows={incidents} sel={sel} onOpen={openIncident} threshold={stats?.threshold ?? 0} /> : <div className="empty">No incidents yet. Import a log and click <b>Ingest &amp; Analyze</b>.</div>}
              </div>
              <div className="box">
                <h2>Grounded Investigator <span>evidence-grounded · cite-or-abstain</span></h2>
                <Investigator detail={detail} inv={inv} />
              </div>
            </div>
          </div>
        )}

        {view === "incidents" && (
          <div className="viewpad">
            <div className="vhead"><h1>Incidents</h1><span className="sub">{incidents.length ? `${incidents.length.toLocaleString()} flagged blocks · click to investigate` : "analyze a run in Command Center first"}</span></div>
            {incidents.length ? (
              <div className="md">
                <div className="box"><IncidentTable rows={incidents} sel={sel} onOpen={openIncident} threshold={stats?.threshold ?? 0} full /></div>
                <div className="box"><h2>Grounded Investigator <span>evidence-grounded · cite-or-abstain</span></h2><Investigator detail={detail} inv={inv} /></div>
              </div>
            ) : (
              <div className="empty">No incidents yet. Go to <b>Command Center</b> and run Ingest &amp; Analyze.</div>
            )}
          </div>
        )}

        {view === "logs" && <LogExplorer jobId={jobId} defaultPath={path} />}
        {view === "model" && <ModelLab />}
        {view === "kb" && <KnowledgeBase />}
        {view === "settings" && <Settings />}
      </div>
    </div>
  );
}
