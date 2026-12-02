import { useEffect, useRef, useState } from "react";
import { api, type LogsPage } from "../api";

const LIMIT = 200;

export default function LogExplorer({
  jobId,
  defaultPath,
}: {
  jobId: string | null;
  defaultPath: string;
}) {
  const [path, setPath] = useState(defaultPath);
  const [q, setQ] = useState("");
  const [onlyAnom, setOnlyAnom] = useState(false);
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<LogsPage | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const qRef = useRef(q);
  qRef.current = q;

  async function load(off: number) {
    setLoading(true); setErr("");
    try {
      const p = await api.logs({
        path: jobId ? undefined : path,
        job_id: jobId,
        offset: off,
        limit: LIMIT,
        q: qRef.current,
        only_anomalous: onlyAnom,
      });
      setPage(p);
      setOffset(off);
      if (p.error) setErr(p.error);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  }

  // initial load + reload when job/filter changes
  useEffect(() => { load(0); /* eslint-disable-next-line */ }, [jobId, onlyAnom]);

  return (
    <div className="viewpad">
      <div className="vhead">
        <h1>Log Explorer</h1>
        <span className="sub">
          raw log lines with their PULSE event id{jobId ? " · filter to anomalous blocks of the current run" : " · analyze a run to flag anomalies"}
        </span>
      </div>

      <div className="logtool">
        {!jobId && (
          <input
            className="search"
            style={{ flex: "0 0 320px" }}
            value={path}
            onChange={(e) => setPath(e.target.value)}
            placeholder="/path/to/log"
            spellCheck={false}
          />
        )}
        <input
          className="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && load(0)}
          placeholder="search text in lines… (Enter)"
          spellCheck={false}
        />
        <label className="chk" title={jobId ? "" : "analyze a run first"}>
          <input type="checkbox" checked={onlyAnom} disabled={!jobId} onChange={(e) => setOnlyAnom(e.target.checked)} />
          anomalous only
        </label>
        <button className="pbtn" onClick={() => load(0)} disabled={loading}>
          {loading ? "…" : "Search"}
        </button>
      </div>

      {err && <div className="abstain" style={{ marginBottom: 12 }}>{err}</div>}

      <div className="logwrap">
        {!page || !page.lines.length ? (
          <div className="empty">{loading ? "Loading…" : "No matching lines."}</div>
        ) : (
          page.lines.map((l) => (
            <div className={`logrow${l.anomaly ? " anom" : ""}`} key={l.line_no}>
              <span className="ln">{l.line_no.toLocaleString()}</span>
              <span className="lv">{l.level}</span>
              <span className="ev">E{l.event_id}</span>
              <span className="cx">{l.content}</span>
            </div>
          ))
        )}
      </div>

      <div className="pager">
        <span>
          {page ? `showing ${page.lines.length} lines from #${offset + 1}` : ""}
          {page && page.scanned ? ` · scanned ${page.scanned.toLocaleString()}` : ""}
        </span>
        <span style={{ display: "flex", gap: 8 }}>
          <button className="pbtn" onClick={() => load(Math.max(0, offset - LIMIT))} disabled={loading || offset === 0}>← Prev</button>
          <button className="pbtn" onClick={() => load(offset + LIMIT)} disabled={loading || !page?.has_more}>Next →</button>
        </span>
      </div>
    </div>
  );
}
