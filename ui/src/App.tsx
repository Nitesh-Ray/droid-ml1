import { useEffect, useMemo, useState } from "react";

type Tab = "overview" | "classifier" | "database";

interface ModelResult {
  name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  note: string;
}

interface NBModel {
  alpha: number;
  log_prior: [number, number];
  default_ll: [number, number];
  log_likelihood: [Record<string, number>, Record<string, number>];
}

const MODELS: ModelResult[] = [
  {
    name: "LinearSVM_Hinge",
    accuracy: 0.9787,
    precision: 0.9291,
    recall: 0.9008,
    f1: 0.9147,
    tn: 895,
    fp: 9,
    fn: 13,
    tp: 118,
    note: "Best F1 & Accuracy (pure Python SGD)",
  },
  {
    name: "LogisticRegression",
    accuracy: 0.9778,
    precision: 0.9355,
    recall: 0.8855,
    f1: 0.9098,
    tn: 896,
    fp: 8,
    fn: 15,
    tp: 116,
    note: "Highest precision (fewest false positives)",
  },
  {
    name: "MultinomialNB",
    accuracy: 0.9633,
    precision: 0.7925,
    recall: 0.9618,
    f1: 0.869,
    tn: 871,
    fp: 33,
    fn: 5,
    tp: 126,
    note: "Highest recall — exported for live browser inference",
  },
];

const TOP_TOKENS = {
  spam: ["<num>", "call", "free", "now", "txt", "ur", "stop", "mobile"],
  ham: ["<num>", "im", "get", "we", "up", "its", "just", "now"],
};

const STOP_WORDS = new Set([
  "the", "to", "i", "a", "you", "and", "in", "is", "u", "for", "of", "my",
  "on", "me", "it", "your", "that", "are", "be", "have", "at", "or", "with",
  "this", "but", "so", "not", "if", "do", "as", "from", "all", "can", "will",
]);

const SAMPLES = [
  "Hey, are we still meeting for lunch at 1pm today?",
  "URGENT! You have won a FREE £1000 cash prize! Call 09061234567 now to claim!",
  "Can you send me the notes from yesterday's lecture?",
];

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/g, " <url> ")
    .replace(/\d+/g, " <num> ")
    .replace(/[!"#$%&'()*+,\-./:;=?@[\\\]^_`{|}~]/g, "")
    .split(/\s+/)
    .filter((t) => t.length > 1 && !STOP_WORDS.has(t));
}

function scoreNB(model: NBModel, text: string) {
  const tokens = tokenize(text);
  let s0 = model.log_prior[0];
  let s1 = model.log_prior[1];
  for (const t of tokens) {
    s0 += model.log_likelihood[0][t] ?? model.default_ll[0];
    s1 += model.log_likelihood[1][t] ?? model.default_ll[1];
  }
  const m = Math.max(s0, s1);
  const e0 = Math.exp(s0 - m);
  const e1 = Math.exp(s1 - m);
  return { spamProb: e1 / (e0 + e1), tokens };
}

export default function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [selectedName, setSelectedName] = useState(MODELS[0].name);
  const [metric, setMetric] = useState<"f1" | "accuracy" | "precision" | "recall">("f1");

  const [nbModel, setNbModel] = useState<NBModel | null>(null);
  const [nbError, setNbError] = useState<string | null>(null);
  const [input, setInput] = useState(SAMPLES[1]);
  const [history, setHistory] = useState<{ text: string; label: "SPAM" | "HAM"; prob: number }[]>([]);

  useEffect(() => {
    fetch("/nb_sms_spam.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: NBModel) => setNbModel(data))
      .catch(() => setNbError("Model file /nb_sms_spam.json not found in public/."));
  }, []);

  const selected = useMemo(
    () => MODELS.find((m) => m.name === selectedName) ?? MODELS[0],
    [selectedName]
  );

  const livePrediction = useMemo(() => {
    if (!nbModel || !input.trim()) return null;
    const { spamProb, tokens } = scoreNB(nbModel, input);
    return {
      spamProb,
      label: spamProb >= 0.5 ? ("SPAM" as const) : ("HAM" as const),
      tokens,
    };
  }, [nbModel, input]);

  function saveToHistory() {
    if (!livePrediction || !input.trim()) return;
    setHistory((prev) => [
      { text: input.trim(), label: livePrediction.label, prob: livePrediction.spamProb },
      ...prev.slice(0, 7),
    ]);
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <div className="eyebrow">ml-proj · black paper edition</div>
          <h1 className="title">SMS Spam Lab</h1>
          <p className="subtitle">Pure-Python ML evaluation, live browser inference &amp; database schema</p>
        </div>

        <nav className="tabs" aria-label="Dashboard sections">
          {(["overview", "classifier", "database"] as Tab[]).map((t) => (
            <button
              key={t}
              className={`tab ${tab === t ? "active" : ""}`}
              onClick={() => setTab(t)}
            >
              {t === "overview" ? "Overview" : t === "classifier" ? "Live Classifier" : "SQL & Setup"}
            </button>
          ))}
        </nav>
      </header>

      {tab === "overview" && (
        <>
          <section className="kpis">
            <div className="card">
              <div className="card-label">Dataset (Deduped)</div>
              <div className="card-value">5,171</div>
              <div className="card-note">4,518 HAM (87.4%) · 653 SPAM (12.6%)</div>
            </div>
            <div className="card">
              <div className="card-label">Best Accuracy</div>
              <div className="card-value">97.87%</div>
              <div className="card-note">LinearSVM_Hinge on 1,035 test rows</div>
            </div>
            <div className="card">
              <div className="card-label">Best F1 Score</div>
              <div className="card-value">0.9147</div>
              <div className="card-note">Prec 0.9291 · Rec 0.9008</div>
            </div>
            <div className="card">
              <div className="card-label">TF-IDF Vocab</div>
              <div className="card-value">3,000</div>
              <div className="card-note">Avg len: 70.9 HAM / 137.7 SPAM</div>
            </div>
          </section>

          <div className="grid-2">
            <section className="card">
              <div className="section-head">
                <h2 className="section-title">Model Comparison</h2>
                <div style={{ display: "flex", gap: 4 }}>
                  {(["f1", "accuracy", "precision", "recall"] as const).map((m) => (
                    <button
                      key={m}
                      className={`btn ${metric === m ? "" : "btn-ghost"}`}
                      style={{ padding: "4px 8px", fontSize: "0.72rem" }}
                      onClick={() => setMetric(m)}
                    >
                      {m.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="bar-list">
                {MODELS.map((m, idx) => (
                  <div
                    key={m.name}
                    className={`bar-row ${selectedName === m.name ? "selected" : ""}`}
                    onClick={() => setSelectedName(m.name)}
                  >
                    <span className="bar-name">{m.name}</span>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${idx === 0 ? "best" : ""}`}
                        style={{ width: `${(m[metric] * 100).toFixed(1)}%` }}
                      />
                    </div>
                    <span className="bar-score">{(m[metric] * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
              <p className="card-note" style={{ marginTop: 14 }}>
                Click any model row to inspect its confusion matrix.
              </p>
            </section>

            <section className="card">
              <div className="section-head">
                <h2 className="section-title">Confusion Matrix</h2>
                <span className="mono-tag">{selected.name}</span>
              </div>

              <div className="cm-grid">
                <div />
                <div className="cm-axis">Pred HAM</div>
                <div className="cm-axis">Pred SPAM</div>

                <div className="cm-axis">Actual HAM</div>
                <div className="cm-cell good">
                  <div className="cm-num">{selected.tn}</div>
                  <div className="cm-lbl">TN</div>
                </div>
                <div className="cm-cell bad">
                  <div className="cm-num">{selected.fp}</div>
                  <div className="cm-lbl">FP</div>
                </div>

                <div className="cm-axis">Actual SPAM</div>
                <div className="cm-cell bad">
                  <div className="cm-num">{selected.fn}</div>
                  <div className="cm-lbl">FN</div>
                </div>
                <div className="cm-cell good">
                  <div className="cm-num">{selected.tp}</div>
                  <div className="cm-lbl">TP</div>
                </div>
              </div>
              <p className="card-note" style={{ marginTop: 12 }}>{selected.note}</p>
            </section>
          </div>

          <section className="card" style={{ marginBottom: 14 }}>
            <div className="section-head">
              <h2 className="section-title">Metrics Breakdown</h2>
              <span className="mono-tag">Test Set (n = 1,035)</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {MODELS.map((m) => (
                    <tr key={m.name}>
                      <td style={{ fontFamily: "var(--mono)" }}>{m.name}</td>
                      <td>{m.accuracy.toFixed(4)}</td>
                      <td>{m.precision.toFixed(4)}</td>
                      <td>{m.recall.toFixed(4)}</td>
                      <td style={{ color: "var(--accent)", fontWeight: 600 }}>{m.f1.toFixed(4)}</td>
                      <td style={{ color: "var(--ink-dim)" }}>{m.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid-2">
            <section className="card">
              <div className="card-label">Top SPAM Tokens</div>
              <div className="token-row">
                {TOP_TOKENS.spam.map((t) => (
                  <span key={t} className="token-chip spam">{t}</span>
                ))}
              </div>
            </section>
            <section className="card">
              <div className="card-label">Top HAM Tokens</div>
              <div className="token-row">
                {TOP_TOKENS.ham.map((t) => (
                  <span key={t} className="token-chip ham">{t}</span>
                ))}
              </div>
            </section>
          </div>
        </>
      )}

      {tab === "classifier" && (
        <section className="card">
          <div className="section-head">
            <h2 className="section-title">Live SMS Classifier</h2>
            <span className="mono-tag">
              {nbModel ? "MultinomialNB · In-Browser" : nbError ? "Unavailable" : "Loading model..."}
            </span>
          </div>

          <textarea
            className="textarea"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Paste or type any SMS message..."
          />

          <div className="actions">
            <button className="btn" onClick={saveToHistory} disabled={!livePrediction}>
              Log Prediction
            </button>
            {SAMPLES.map((s, idx) => (
              <button key={idx} className="btn btn-ghost" onClick={() => setInput(s)}>
                Sample {idx + 1}
              </button>
            ))}
          </div>

          {nbError && <p className="card-note" style={{ color: "var(--spam)", marginTop: 12 }}>{nbError}</p>}

          {livePrediction && (
            <div className={`verdict ${livePrediction.label === "SPAM" ? "spam" : "ham"}`}>
              <div>
                <div className="card-label" style={{ marginBottom: 4 }}>Prediction</div>
                <span className={`pill ${livePrediction.label === "SPAM" ? "spam" : "ham"}`}>
                  {livePrediction.label}
                </span>
              </div>
              <div style={{ textAlign: "right" }}>
                <div className="card-label" style={{ marginBottom: 2 }}>Spam Probability</div>
                <div className="card-value" style={{ fontSize: "1.3rem" }}>
                  {(livePrediction.spamProb * 100).toFixed(2)}%
                </div>
              </div>
            </div>
          )}

          {livePrediction && livePrediction.tokens.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="card-label">Tokenized Input ({livePrediction.tokens.length})</div>
              <div className="token-row">
                {livePrediction.tokens.map((tok, i) => (
                  <span key={`${tok}-${i}`} className="token-chip">{tok}</span>
                ))}
              </div>
            </div>
          )}

          {history.length > 0 && (
            <div style={{ marginTop: 22 }}>
              <div className="card-label">Recent Predictions</div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Label</th>
                      <th>Prob</th>
                      <th>Message</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((h, i) => (
                      <tr key={i}>
                        <td>
                          <span className={`pill ${h.label === "SPAM" ? "spam" : "ham"}`}>
                            {h.label}
                          </span>
                        </td>
                        <td>{(h.prob * 100).toFixed(1)}%</td>
                        <td style={{ color: "var(--ink-dim)" }}>{h.text}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {tab === "database" && (
        <div className="grid-2">
          <section className="card">
            <div className="section-head">
              <h2 className="section-title">SQLite (Built-in)</h2>
              <span className="mono-tag">db/sqlite_schema.sql</span>
            </div>
            <p className="subtitle">Creates <code>data/sms_spam.db</code> with 5,171 rows.</p>
            <pre className="code-block">{`python3 db/load_sqlite.py

# Quick query
python3 -c "import sqlite3; c=sqlite3.connect('data/sms_spam.db'); print(c.execute('SELECT label, COUNT(*) FROM messages GROUP BY label').fetchall())"`}</pre>
          </section>

          <section className="card">
            <div className="section-head">
              <h2 className="section-title">PostgreSQL</h2>
              <span className="mono-tag">db/postgres_schema.sql</span>
            </div>
            <p className="subtitle">Apply schema and bulk import CSV via <code>psql</code>.</p>
            <pre className="code-block">{`createdb sms_spam
psql -d sms_spam -f db/postgres_schema.sql
psql -d sms_spam -c "\\copy messages (label, text) FROM 'data/sms_spam.csv' WITH (FORMAT csv, HEADER true);"`}</pre>
          </section>
        </div>
      )}
    </div>
  );
}
