import { AlertCircle, AlertTriangle, ArrowRight, FlaskConical, GitPullRequest, Square } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { formatNumber, safeStorage } from "../lib/format";
import type { Citation } from "../lib/highlight";
import type { ImpactReport, ImpactSymbol, Repo } from "../lib/types";
import { Markdown } from "./Markdown";
import { SourcePeek } from "./SourcePeek";

type Source = "pr" | "diff";

const DEPTH_LABEL: Record<number, string> = { 1: "Calls the change directly", 2: "Two calls away", 3: "Three calls away" };
const depthLabel = (d: number) => DEPTH_LABEL[d] ?? `${d} calls away`;

function Location({ sym, onOpen }: { sym: ImpactSymbol; onOpen: (c: Citation) => void }) {
  const range = sym.start === sym.end ? `${sym.start}` : `${sym.start}–${sym.end}`;
  return (
    <button className="impact-loc mono" onClick={() => onOpen({ path: sym.path, start: sym.start, end: sym.end })} title="Show the code">
      {sym.path}
      <span className="muted">:{range}</span>
    </button>
  );
}

/** "What does this change affect?" Paste a diff or a pull request URL; get the blast radius from the call graph. */
export function ImpactPanel({ repo }: { repo: Repo }) {
  const [source, setSourceState] = useState<Source>(() => safeStorage.get<Source>("codeintel.impact.source", "pr"));
  const [prUrl, setPrUrl] = useState("");
  const [diff, setDiff] = useState("");
  const [depth, setDepth] = useState(3);
  const [explain, setExplainState] = useState(() => safeStorage.get<boolean>("codeintel.impact.explain", true));
  const [report, setReport] = useState<ImpactReport | null>(null);
  const [review, setReview] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [peek, setPeek] = useState<Citation | null>(null);
  const abort = useRef<AbortController | null>(null);

  const setSource = (next: Source) => {
    setSourceState(next);
    safeStorage.set("codeintel.impact.source", next);
  };
  const setExplain = (next: boolean) => {
    setExplainState(next);
    safeStorage.set("codeintel.impact.explain", next);
  };

  useEffect(() => {
    abort.current?.abort();
    setReport(null);
    setReview("");
    setError(null);
    setPeek(null);
    setPrUrl("");
    setDiff("");
  }, [repo.id]);
  useEffect(() => () => abort.current?.abort(), []);

  const canRun = !busy && (source === "pr" ? prUrl.trim().length > 0 : diff.trim().length > 0);

  const run = async (e?: FormEvent) => {
    e?.preventDefault();
    if (!canRun) return;
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    setError(null);
    setReport(null);
    setReview("");
    setPeek(null);
    try {
      const body = source === "pr" ? { pr_url: prUrl.trim() } : { diff };
      for await (const event of api.impact(repo.id, { ...body, max_depth: depth, explain }, controller.signal)) {
        if (event.type === "impact") setReport(event.report);
        else if (event.type === "token") setReview((r) => r + event.text);
        else if (event.type === "error") setError(event.message);
      }
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (abort.current === controller) abort.current = null;
      setBusy(false);
    }
  };

  const closePeek = useCallback(() => setPeek(null), []);
  const groups = report ? [...new Set(report.impacted.map((i) => i.depth))].sort((a, b) => a - b) : [];
  const sourceCount = report ? report.impacted.filter((i) => !i.test).length : 0;

  return (
    <div className={`chat-layout${peek ? " with-peek" : ""}`}>
      <section className="chat">
        <div className="chat-scroll">
          <div className="chat-column impact">
            <div className="impact-intro">
              <h2>What does this change affect?</h2>
              <p className="muted">
                Paste a pull request or a diff. The changed lines are matched to functions in the knowledge graph, then followed up the call graph to the
                code, tests and modules that depend on them.
              </p>
            </div>

            <form className="impact-form" onSubmit={run}>
              <div className="segmented small" role="tablist" aria-label="Change source">
                <button type="button" role="tab" aria-selected={source === "pr"} className={source === "pr" ? "active" : ""} onClick={() => setSource("pr")}>
                  <GitPullRequest size={14} />
                  Pull request
                </button>
                <button type="button" role="tab" aria-selected={source === "diff"} className={source === "diff" ? "active" : ""} onClick={() => setSource("diff")}>
                  Diff
                </button>
              </div>
              {source === "pr" ? (
                <input
                  type="text"
                  className="mono"
                  value={prUrl}
                  onChange={(e) => setPrUrl(e.target.value)}
                  placeholder={`${repo.url}/pull/123`}
                  aria-label="Pull request URL"
                  spellCheck={false}
                />
              ) : (
                <textarea
                  className="impact-diff mono"
                  value={diff}
                  onChange={(e) => setDiff(e.target.value)}
                  placeholder={"Paste the output of git diff, e.g.\n\ndiff --git a/src/app.py b/src/app.py\n@@ -10,3 +10,4 @@ ..."}
                  aria-label="Unified diff"
                  spellCheck={false}
                />
              )}
              <div className="impact-options">
                <label className="impact-option">
                  Follow callers
                  <select value={depth} onChange={(e) => setDepth(Number(e.target.value))} aria-label="Levels of callers to follow">
                    {[1, 2, 3, 4, 5, 6].map((d) => (
                      <option key={d} value={d}>
                        {d} {d === 1 ? "level" : "levels"}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="impact-option">
                  <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
                  Write a review with the model
                </label>
                {busy ? (
                  <button type="button" className="button secondary" onClick={() => abort.current?.abort()}>
                    <Square size={14} />
                    Stop
                  </button>
                ) : (
                  <button type="submit" className="button primary" disabled={!canRun}>
                    Analyse
                    <ArrowRight size={16} />
                  </button>
                )}
              </div>
              {source === "pr" && (
                <p className="muted small">The PR is fetched from GitHub. Line numbers refer to the indexed commit, so index the PR's base branch for exact results.</p>
              )}
            </form>

            {error && (
              <div className="answer-error">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
            {busy && !report && <p className="muted pending">Analysing the change</p>}

            {report && (
              <div className="impact-report">
                {report.pull_request && (
                  <p className="impact-pr">
                    <GitPullRequest size={16} />
                    <a href={report.pull_request.url} target="_blank" rel="noreferrer noopener">
                      #{report.pull_request.number} {report.pull_request.title}
                    </a>
                  </p>
                )}
                {report.stale_index && (
                  <div className="notice warning">
                    <AlertTriangle size={16} />
                    <span>This pull request is based on a different commit than the one indexed, so some line numbers may be off. Re-index to match.</span>
                  </div>
                )}

                <div className={`impact-risk risk-${report.risk}`}>
                  <span className="impact-risk-label">{report.risk} risk</span>
                  <ul>
                    {report.risk_reasons.map((r) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                </div>

                <dl className="impact-stats">
                  <div>
                    <dt>Changed</dt>
                    <dd>{formatNumber(report.changed.length)}</dd>
                  </div>
                  <div>
                    <dt>Affected</dt>
                    <dd>{formatNumber(sourceCount)}</dd>
                  </div>
                  <div>
                    <dt>Tests</dt>
                    <dd>{formatNumber(report.tests.length)}</dd>
                  </div>
                  <div>
                    <dt>Modules</dt>
                    <dd>{formatNumber(report.modules.length)}</dd>
                  </div>
                </dl>

                {(review || (busy && explain)) && (
                  <section className="impact-section">
                    <h3>Review</h3>
                    {review ? <Markdown text={review} onCite={setPeek} /> : <p className="muted pending">Writing the review</p>}
                  </section>
                )}

                <section className="impact-section">
                  <h3>Changed code</h3>
                  {report.changed.length === 0 ? (
                    <p className="muted small">No indexed function, method or class contains the changed lines.</p>
                  ) : (
                    <ul className="impact-list">
                      {report.changed.map((c) => (
                        <li key={`${c.path}:${c.qualname}`}>
                          <span className="impact-name mono">{c.qualname}</span>
                          <span className="impact-kind">{c.kind}</span>
                          <Location sym={c} onOpen={setPeek} />
                          <span className="impact-note">
                            {c.removed ? "deleted" : `${c.lines_changed} ${c.lines_changed === 1 ? "line" : "lines"}`} · {c.callers}{" "}
                            {c.callers === 1 ? "caller" : "callers"}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>

                {groups.map((d) => (
                  <section className="impact-section" key={d}>
                    <h3>
                      {depthLabel(d)} <span className="muted">{report.impacted.filter((i) => i.depth === d).length}</span>
                    </h3>
                    <ul className="impact-list">
                      {report.impacted
                        .filter((i) => i.depth === d)
                        .map((i) => (
                          <li key={`${i.path}:${i.qualname}`}>
                            <span className="impact-name mono">{i.qualname}</span>
                            {i.test && (
                              <span className="impact-tag">
                                <FlaskConical size={12} />
                                test
                              </span>
                            )}
                            <Location sym={i} onOpen={setPeek} />
                            <span className="impact-note mono">→ {i.via}</span>
                          </li>
                        ))}
                    </ul>
                  </section>
                ))}
                {report.truncated && <p className="muted small">Stopped after 200 dependents. Lower the depth to focus on the closest ones.</p>}

                {report.dependent_files.length > 0 && (
                  <section className="impact-section">
                    <h3>
                      Files that import a changed file <span className="muted">{report.dependent_files.length}</span>
                    </h3>
                    <ul className="impact-files mono">
                      {report.dependent_files.map((p) => (
                        <li key={p}>{p}</li>
                      ))}
                    </ul>
                  </section>
                )}

                <section className="impact-section">
                  <h3>Tests</h3>
                  {report.tests.length ? (
                    <ul className="impact-files mono">
                      {report.tests.map((p) => (
                        <li key={p}>{p}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="muted small">No tests call or import the changed code.</p>
                  )}
                </section>

                {report.modules.length > 0 && (
                  <section className="impact-section">
                    <h3>Modules</h3>
                    <p className="impact-modules">
                      {report.modules.map((m) => (
                        <span key={m} className="impact-tag">
                          {m}
                        </span>
                      ))}
                    </p>
                  </section>
                )}

                <section className="impact-section">
                  <h3>
                    Changed files <span className="muted">{report.files.length}</span>
                  </h3>
                  <ul className="impact-files mono">
                    {report.files.map((f) => (
                      <li key={`${f.old_path}:${f.path}`}>
                        <span className={`impact-status status-${f.status}`}>{f.status}</span> {f.path}
                        {f.status === "renamed" && f.old_path && <span className="muted"> (from {f.old_path})</span>}
                        <span className="muted">
                          {" "}
                          +{f.added} −{f.removed}
                          {!f.indexed && f.status !== "added" ? " · not indexed" : ""}
                        </span>
                      </li>
                    ))}
                  </ul>
                </section>
              </div>
            )}
          </div>
        </div>
      </section>

      {peek && <SourcePeek repo={repo} citation={peek} sources={[]} onClose={closePeek} />}
    </div>
  );
}
