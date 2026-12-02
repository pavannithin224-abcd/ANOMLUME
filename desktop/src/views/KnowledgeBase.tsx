import { useEffect, useState } from "react";
import { api, type KbDocMeta } from "../api";

/* minimal, safe inline renderer: **bold** and `code` */
function inline(text: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let mt: RegExpExecArray | null;
  let i = 0;
  while ((mt = re.exec(text))) {
    if (mt.index > last) out.push(text.slice(last, mt.index));
    const tok = mt[0];
    if (tok.startsWith("**")) out.push(<strong key={i++}>{tok.slice(2, -2)}</strong>);
    else out.push(<code key={i++}>{tok.slice(1, -1)}</code>);
    last = mt.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function Markdown({ src }: { src: string }) {
  const lines = src.split("\n");
  const blocks: React.ReactNode[] = [];
  let list: string[] = [];
  let para: string[] = [];
  let k = 0;
  const flushList = () => {
    if (list.length) { blocks.push(<ul key={k++}>{list.map((li, j) => <li key={j}>{inline(li)}</li>)}</ul>); list = []; }
  };
  const flushPara = () => {
    if (para.length) { blocks.push(<p key={k++}>{inline(para.join(" "))}</p>); para = []; }
  };
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (line.startsWith("### ")) { flushList(); flushPara(); blocks.push(<h3 key={k++}>{inline(line.slice(4))}</h3>); }
    else if (line.startsWith("## ")) { flushList(); flushPara(); blocks.push(<h2 key={k++}>{inline(line.slice(3))}</h2>); }
    else if (line.startsWith("# ")) { flushList(); flushPara(); blocks.push(<h1 key={k++}>{inline(line.slice(2))}</h1>); }
    else if (/^[-*] /.test(line)) { flushPara(); list.push(line.slice(2)); }
    else if (line.trim() === "") { flushList(); flushPara(); }
    else { flushList(); para.push(line); }
  }
  flushList(); flushPara();
  return <div className="kbdoc">{blocks}</div>;
}

export default function KnowledgeBase() {
  const [docs, setDocs] = useState<KbDocMeta[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const [md, setMd] = useState<string>("");
  const [err, setErr] = useState("");

  useEffect(() => {
    api.kb().then((r) => {
      setDocs(r.docs);
      if (r.docs.length) open(r.docs[0].id);
    }).catch((e) => setErr(String(e)));
    // eslint-disable-next-line
  }, []);

  async function open(id: string) {
    setActive(id);
    try { setMd((await api.kbDoc(id)).markdown); }
    catch (e) { setMd(`Error: ${e}`); }
  }

  if (err) return <div className="viewpad"><div className="abstain">{err}</div></div>;

  return (
    <div className="viewpad">
      <div className="vhead">
        <h1>Knowledge Base</h1>
        <span className="sub">the HDFS docs the Grounded Investigator cites from · {docs.length} documents</span>
      </div>
      <div className="kbwrap">
        <div className="kbnav">
          {docs.map((d) => (
            <button key={d.id} className={`kbitem${active === d.id ? " on" : ""}`} onClick={() => open(d.id)}>
              {d.title}
              <div className="c">{d.id}</div>
            </button>
          ))}
        </div>
        {md ? <Markdown src={md} /> : <div className="kbdoc muted">Select a document.</div>}
      </div>
    </div>
  );
}
