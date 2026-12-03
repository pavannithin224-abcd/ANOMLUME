import { useEffect, useState } from "react";
import { api, type LlmConfig, type LlmTestResult } from "../api";

type Provider = "none" | "ollama" | "anthropic" | "openai";

const PROVIDERS: { id: Provider; label: string; tag: "local" | "cloud" | "def"; desc: string }[] = [
  { id: "none", label: "None", tag: "def", desc: "Detection + retrieval only. The Investigator finds evidence and abstains instead of writing prose. Fully local, nothing to configure." },
  { id: "ollama", label: "Local — Ollama", tag: "local", desc: "Talks to a local Ollama server. Install Ollama, then `ollama pull qwen2.5:1.5b`. Nothing leaves your machine." },
  { id: "anthropic", label: "Anthropic", tag: "cloud", desc: "Use your Claude subscription for explanations." },
  { id: "openai", label: "OpenAI", tag: "cloud", desc: "Use your OpenAI key for explanations." },
];

const DEFAULT_MODEL: Record<Provider, string> = {
  none: "",
  ollama: "qwen2.5:1.5b",
  anthropic: "claude-haiku-4-5",
  openai: "gpt-4o-mini",
};

export default function Settings() {
  const [cfg, setCfg] = useState<LlmConfig | null>(null);
  const [provider, setProvider] = useState<Provider>("none");
  const [model, setModel] = useState("");
  const [endpoint, setEndpoint] = useState("http://localhost:11434");
  const [apiKey, setApiKey] = useState("");
  const [test, setTest] = useState<LlmTestResult | null>(null);
  const [testing, setTesting] = useState(false);
  const [saved, setSaved] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.getLlmConfig()
      .then((c) => {
        setCfg(c);
        setProvider(c.provider === "local_llama" ? "none" : (c.provider as Provider));
        setModel(c.model);
        if (c.endpoint) setEndpoint(c.endpoint);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  function pick(p: Provider) {
    setProvider(p);
    setTest(null);
    setSaved(false);
    if (!model || model === DEFAULT_MODEL[cfg?.provider as Provider]) setModel(DEFAULT_MODEL[p]);
    else setModel(DEFAULT_MODEL[p]);
  }

  async function save() {
    setErr(""); setSaved(false);
    try {
      const c = await api.setLlmConfig({ provider, model, endpoint, api_key: apiKey || null });
      setCfg(c); setApiKey(""); setSaved(true);
    } catch (e) { setErr(String(e)); }
  }

  async function runTest() {
    setTesting(true); setTest(null); setErr("");
    try {
      // save first so the backend tests the selected provider with the entered values
      await api.setLlmConfig({ provider, model, endpoint, api_key: apiKey || null });
      setApiKey("");
      const r = await api.testLlm();
      setTest(r);
      setCfg(await api.getLlmConfig());
    } catch (e) { setErr(String(e)); } finally { setTesting(false); }
  }

  const needsKey = provider === "anthropic" || provider === "openai";
  const isCloud = needsKey;

  return (
    <div className="viewpad">
      <div className="vhead"><h1>Settings</h1><span className="sub">Grounded Investigator · choose what writes the explanation. PULSE still decides anomalies.</span></div>

      {err && <div className="abstain" style={{ marginBottom: 12 }}>{err}</div>}

      <div className="setcard">
        <div className="seclab">LLM provider</div>
        {PROVIDERS.map((p) => (
          <div key={p.id} className={`opt${provider === p.id ? " on" : ""}`} onClick={() => pick(p.id)}>
            <span className="rdot" />
            <div style={{ flex: 1 }}>
              <div className="ot">{p.label}<span className={`tag ${p.tag}`}>{p.tag === "def" ? "default" : p.tag === "local" ? "fully offline" : "cloud"}</span></div>
              <div className="od">{p.desc}</div>

              {provider === p.id && p.id === "ollama" && (
                <div className="setfields">
                  <label>Endpoint</label><input value={endpoint} onChange={(e) => setEndpoint(e.target.value)} spellCheck={false} />
                  <label>Model</label><input value={model} onChange={(e) => setModel(e.target.value)} spellCheck={false} />
                </div>
              )}
              {provider === p.id && needsKey && (
                <div className="setfields">
                  <label>API key</label>
                  <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder={cfg?.has_key ? "•••••••• (saved — leave blank to keep)" : "paste key"} spellCheck={false} />
                  <label>Model</label><input value={model} onChange={(e) => setModel(e.target.value)} spellCheck={false} />
                </div>
              )}
            </div>
          </div>
        ))}

        {provider !== "none" && (
          <div className="setrow">
            <button className="pbtn" onClick={runTest} disabled={testing}>{testing ? "Testing…" : "Test connection"}</button>
            {test && (test.ok
              ? <span className="ok">● reachable{test.sample ? ` · ${test.sample.slice(0, 40)}` : ""}</span>
              : <span className="bad">● {test.error?.slice(0, 80) ?? "failed"}</span>)}
          </div>
        )}

        {isCloud && (
          <div className="pbanner">⚠ <div><b>Cloud privacy:</b> with {provider === "anthropic" ? "Anthropic" : "OpenAI"} selected, the retrieved evidence passages for an incident are sent to that provider. Detection stays local. Your key is stored only on this machine, never in the project.</div></div>
        )}
      </div>

      <div className="setcard">
        <div className="seclab">Guarantees (all providers)</div>
        <div className="rules">
          • <b>PULSE decides</b> what is anomalous — the LLM never does.<br />
          • The LLM <b>never executes commands</b> — it only explains.<br />
          • Every answer passes the <b>cite-or-abstain verifier</b>; unverifiable claims are dropped.<br />
          • Switch back to <b>None</b> anytime — detection and retrieval keep working.
        </div>
        <div className="setrow">
          <button className="btn go" onClick={save}>Save</button>
          {saved && <span className="ok">saved — provider: {cfg?.provider}</span>}
        </div>
      </div>
    </div>
  );
}
