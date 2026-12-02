import { useEffect, useState } from "react";
import { api, type Metrics } from "../api";

export default function ModelLab() {
  const [m, setM] = useState<Metrics | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    api.metrics().then(setM).catch((e) => setErr(String(e)));
  }, []);

  if (err) return <div className="viewpad"><div className="abstain">{err}</div></div>;
  if (!m) return <div className="viewpad"><div className="muted">Loading metrics…</div></div>;

  const d = m.detector;
  const maxBar = Math.max(...d.baselines.map((b) => b.pr_auc), 1);

  return (
    <div className="viewpad">
      <div className="vhead">
        <h1>Model Lab</h1>
        <span className="sub">PULSE — frozen, once-only test evaluation (no number tuned on test)</span>
      </div>

      <div className="mlgrid">
        <div className="mcard"><div className="k">PR-AUC (test)</div><div className="v ac">{d.pr_auc.toFixed(3)}</div><div className="s">±{d.pr_auc_std.toFixed(4)} · CI [{d.pr_auc_ci[0]}, {d.pr_auc_ci[1]}]</div></div>
        <div className="mcard"><div className="k">ROC-AUC</div><div className="v">{d.roc_auc.toFixed(4)}</div><div className="s">ranking quality</div></div>
        <div className="mcard"><div className="k">Retrieval R@5</div><div className="v">{m.retrieval.recall_at_5.toFixed(3)}</div><div className="s">MRR@10 {m.retrieval.mrr_at_10.toFixed(3)} · {m.retrieval.n_questions} Q</div></div>
        <div className="mcard"><div className="k">Off-domain abstention</div><div className="v ac">{m.investigator.off_domain_abstention}</div><div className="s">over-abstention {m.investigator.over_abstention}</div></div>
      </div>

      <div className="box" style={{ padding: "14px 16px", marginBottom: 14 }}>
        <div className="seclab" style={{ marginBottom: 12 }}>Detector vs baselines — PR-AUC (ranking)</div>
        {d.baselines.map((b) => (
          <div className="barrow" key={b.name}>
            <span className={`bn${b.ours ? " ours" : ""}`}>{b.name}</span>
            <span className="bartrack"><span className="barfill" style={{ width: `${(b.pr_auc / maxBar) * 100}%`, background: b.ours ? "var(--acc)" : "#3d3a39" }} /></span>
            <span className="barval">{b.pr_auc.toFixed(3)}</span>
          </div>
        ))}
      </div>

      <div className="box" style={{ padding: "14px 16px", marginBottom: 14 }}>
        <div className="seclab" style={{ marginBottom: 10 }}>Operating points (thresholds from val-normal)</div>
        <table>
          <thead><tr><th>eval FPR %</th><th>recall</th><th>precision</th><th>F1</th></tr></thead>
          <tbody>
            {d.operating_points.map((op, i) => (
              <tr key={i} style={{ cursor: "default" }}>
                <td className="bid">{op.fpr.toFixed(4)}</td>
                <td className="bid">{op.recall.toFixed(3)}</td>
                <td className="bid">{op.precision.toFixed(3)}</td>
                <td className="bid" style={{ color: "var(--acc)" }}>{op.f1.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="box" style={{ padding: "14px 16px" }}>
        <div className="seclab" style={{ marginBottom: 8 }}>Honest verdict</div>
        <div className="verdictnote">
          Count-lookup baseline wins the operating point (F1 {d.lookup.f1.toFixed(4)} @ {d.lookup.fpr_pct}% FPR). {d.lookup.note}
        </div>
        <div className="muted" style={{ marginTop: 10, fontFamily: "var(--mono)", fontSize: 10.5 }}>
          config: {m.config.model} · hidden {m.config.hidden} · layers {m.config.layers} · seed {m.config.seed} · agg {m.config.aggregation} · FPR {m.config.fpr_operating}
        </div>
      </div>
    </div>
  );
}
