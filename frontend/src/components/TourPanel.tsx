import { AlertCircle, RefreshCw, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import { formatNumber } from "../lib/format";
import type { Citation } from "../lib/highlight";
import type { Repo, Tour, TourModule, TourSymbol } from "../lib/types";
import { Markdown } from "./Markdown";
import { SourcePeek } from "./SourcePeek";

interface Props {
  repo: Repo;
  onOpenFile: (path: string) => void;
}

const BOX_W = 220;
const BOX_H = 58;
const COL_GAP = 28;
const ROW_GAP = 56;
const PAD = 16;

interface Placed {
  module: TourModule;
  x: number;
  y: number;
}

/** Layered layout: modules that build on others at the top, the foundations they use at the bottom. */
function layout(modules: TourModule[]): { placed: Map<number, Placed>; width: number; height: number } {
  const maxLayer = Math.max(0, ...modules.map((m) => m.layer));
  const rows: TourModule[][] = Array.from({ length: maxLayer + 1 }, () => []);
  for (const m of modules) rows[maxLayer - m.layer].push(m);
  const widest = Math.max(1, ...rows.map((r) => r.length));
  const width = PAD * 2 + widest * BOX_W + (widest - 1) * COL_GAP;
  const placed = new Map<number, Placed>();
  rows.forEach((row, ri) => {
    // Order each row by where its neighbours already sit, to keep arrows from crossing.
    const score = (m: TourModule) => {
      const xs = [...m.used_by, ...m.depends_on].map((e) => placed.get(e.id)?.x).filter((x): x is number => x !== undefined);
      return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : width / 2;
    };
    row.sort((a, b) => score(a) - score(b));
    const rowWidth = row.length * BOX_W + (row.length - 1) * COL_GAP;
    const left = (width - rowWidth) / 2;
    row.forEach((m, ci) => placed.set(m.id, { module: m, x: left + ci * (BOX_W + COL_GAP), y: PAD + ri * (BOX_H + ROW_GAP) }));
  });
  return { placed, width, height: PAD * 2 + rows.length * BOX_H + (rows.length - 1) * ROW_GAP };
}

function ModuleMap({ tour, selected, onSelect }: { tour: Tour; selected: number | null; onSelect: (id: number) => void }) {
  const source = useMemo(() => tour.modules.filter((m) => !m.secondary), [tour]);
  const { placed, width, height } = useMemo(() => layout(source), [source]);
  const maxWeight = Math.max(1, ...tour.edges.map((e) => e.weight));
  if (source.length < 2) return null;

  return (
    <div className="tour-map-scroll">
      <svg className="tour-map" viewBox={`0 0 ${width + 60} ${height}`} width={width + 60} height={height} role="img" aria-label="Modules and the modules they use">
        <defs>
          <marker id="tour-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L8 4 L0 8 z" className="tour-arrow" />
          </marker>
          <marker id="tour-arrow-on" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L8 4 L0 8 z" className="tour-arrow on" />
          </marker>
        </defs>
        {tour.edges.map((e) => {
          const a = placed.get(e.source);
          const b = placed.get(e.target);
          if (!a || !b) return null;
          const on = selected !== null && (e.source === selected || e.target === selected);
          const down = b.y > a.y;
          // Dependencies point down; the few that point back up loop around the right-hand side.
          const x1 = down ? a.x + BOX_W / 2 : a.x + BOX_W;
          const y1 = down ? a.y + BOX_H : a.y + BOX_H / 2;
          const x2 = down ? b.x + BOX_W / 2 : b.x + BOX_W;
          const y2 = down ? b.y : b.y + BOX_H / 2;
          const bulge = Math.max(x1, x2) + 36 + Math.abs(y1 - y2) * 0.08;
          const d = down
            ? `M${x1} ${y1} C${x1} ${y1 + ROW_GAP / 2}, ${x2} ${y2 - ROW_GAP / 2}, ${x2} ${y2}`
            : `M${x1} ${y1} C${bulge} ${y1}, ${bulge} ${y2}, ${x2} ${y2}`;
          return (
            <path
              key={`${e.source}-${e.target}`}
              d={d}
              className={`tour-edge${on ? " on" : ""}${selected !== null && !on ? " dim" : ""}`}
              strokeWidth={1 + 2.5 * Math.sqrt(e.weight / maxWeight)}
              markerEnd={`url(#${on ? "tour-arrow-on" : "tour-arrow"})`}
            />
          );
        })}
        {[...placed.values()].map(({ module: m, x, y }) => (
          <g
            key={m.id}
            className={`tour-node${selected === m.id ? " on" : ""}`}
            transform={`translate(${x} ${y})`}
            onClick={() => onSelect(m.id)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSelect(m.id)}
          >
            <rect width={BOX_W} height={BOX_H} rx={10} />
            <text x={14} y={24} className="tour-node-title">
              {m.title.length > 28 ? `${m.title.slice(0, 27)}…` : m.title}
            </text>
            <text x={14} y={43} className="tour-node-meta">
              {m.files.length} {m.files.length === 1 ? "file" : "files"} · used by {m.used_by.length}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function SymbolLink({ sym, onOpen }: { sym: TourSymbol; onOpen: (c: Citation) => void }) {
  return (
    <button className="tour-symbol mono" onClick={() => onOpen({ path: sym.path, start: sym.start, end: sym.end })} title={sym.signature || sym.qualname}>
      <span className="tour-symbol-kind">{sym.kind === "class" ? "class" : sym.kind === "constant" ? "const" : "fn"}</span>
      {sym.qualname}
    </button>
  );
}

/** Onboarding view: a written guide, the files to read first, and how the modules fit together. */
export function TourPanel({ repo, onOpenFile }: Props) {
  const [tour, setTour] = useState<Tour | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [guide, setGuide] = useState("");
  const [writing, setWriting] = useState(false);
  const [guideError, setGuideError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [peek, setPeek] = useState<Citation | null>(null);
  const abort = useRef<AbortController | null>(null);
  const cards = useRef(new Map<number, HTMLElement>());

  useEffect(() => {
    let cancelled = false;
    abort.current?.abort();
    setTour(null);
    setError(null);
    setGuide("");
    setGuideError(null);
    setSelected(null);
    setPeek(null);
    api
      .tour(repo.id)
      .then((t) => {
        if (cancelled) return;
        setTour(t);
        setGuide(t.guide ?? "");
      })
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, repo.commit]);
  useEffect(() => () => abort.current?.abort(), []);

  const writeGuide = async (refresh: boolean) => {
    const controller = new AbortController();
    abort.current = controller;
    setWriting(true);
    setGuideError(null);
    setGuide("");
    try {
      for await (const event of api.guide(repo.id, refresh, controller.signal)) {
        if (event.type === "token") setGuide((g) => g + event.text);
        else if (event.type === "error") setGuideError(event.message);
      }
    } catch (err) {
      if (!controller.signal.aborted) setGuideError(err instanceof Error ? err.message : String(err));
    } finally {
      if (abort.current === controller) abort.current = null;
      setWriting(false);
    }
  };

  const selectModule = (id: number) => {
    setSelected((cur) => (cur === id ? null : id));
    cards.current.get(id)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const titles = useMemo(() => new Map(tour?.modules.map((m) => [m.id, m.title]) ?? []), [tour]);
  const closePeek = useCallback(() => setPeek(null), []);

  return (
    <div className={`chat-layout${peek ? " with-peek" : ""}`}>
      <section className="chat">
        <div className="chat-scroll">
          <div className="chat-column tour">
            <div className="impact-intro">
              <h2>Guided tour</h2>
              <p className="muted">Where to start in {repo.full_name}: what to read first, and how the parts depend on each other.</p>
            </div>

            {error && (
              <div className="answer-error">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
            {!tour && !error && <p className="muted pending">Loading the tour</p>}

            {tour && (
              <>
                <section className="tour-guide">
                  <header>
                    <h3>Guide</h3>
                    {writing ? (
                      <button className="button secondary small" onClick={() => abort.current?.abort()}>
                        <Square size={12} />
                        Stop
                      </button>
                    ) : guide ? (
                      <button className="button secondary small" onClick={() => void writeGuide(true)} title="Write a new guide">
                        <RefreshCw size={12} />
                        Rewrite
                      </button>
                    ) : null}
                  </header>
                  {guide ? (
                    <Markdown text={guide} onCite={setPeek} />
                  ) : writing ? (
                    <p className="muted pending">Reading the project</p>
                  ) : (
                    <div className="tour-guide-empty">
                      <p className="muted small">The model reads the README, the central files and the modules, and writes a short guide. It's saved for this commit.</p>
                      <button className="button primary" onClick={() => void writeGuide(false)}>
                        <Sparkles size={16} />
                        Write the guide
                      </button>
                    </div>
                  )}
                  {guideError && (
                    <div className="answer-error">
                      <AlertCircle size={16} />
                      <span>{guideError}</span>
                    </div>
                  )}
                </section>

                {tour.stops.length > 0 && (
                  <section className="impact-section">
                    <h3>Read these first</h3>
                    <ol className="tour-stops">
                      {tour.stops.map((stop, n) => (
                        <li key={stop.path}>
                          <span className="tour-step mono">{n + 1}</span>
                          <div className="tour-stop-body">
                            <button className="tour-path mono" onClick={() => onOpenFile(stop.path)} title="Open in Files">
                              {stop.path}
                            </button>
                            <p className="tour-reason">{stop.reason}</p>
                            {stop.symbols.length > 0 && (
                              <p className="tour-symbols">
                                {stop.symbols.map((s) => (
                                  <SymbolLink key={`${s.path}:${s.qualname}`} sym={s} onOpen={setPeek} />
                                ))}
                              </p>
                            )}
                          </div>
                        </li>
                      ))}
                    </ol>
                  </section>
                )}

                {tour.modules.filter((m) => !m.secondary).length > 1 && (
                  <section className="impact-section">
                    <h3>How it fits together</h3>
                    <p className="muted small tour-map-hint">Each module uses the ones below it: arrows point from a module to the code it uses. Click one to see its details.</p>
                    <ModuleMap tour={tour} selected={selected} onSelect={selectModule} />
                  </section>
                )}

                <section className="impact-section">
                  <h3>
                    Modules <span className="muted">{tour.modules.length}</span>
                  </h3>
                  <div className="tour-modules">
                    {tour.modules.map((m) => (
                      <article
                        key={m.id}
                        ref={(el) => {
                          if (el) cards.current.set(m.id, el);
                          else cards.current.delete(m.id);
                        }}
                        className={`tour-module${selected === m.id ? " on" : ""}`}
                        onClick={() => setSelected(m.id)}
                      >
                        <header>
                          <h4>{m.title}</h4>
                          <span className="muted small">
                            {formatNumber(m.files.length)} {m.files.length === 1 ? "file" : "files"}
                            {m.secondary ? " · tests & docs" : ""}
                          </span>
                        </header>
                        <p className="tour-module-summary">{m.summary}</p>
                        {(m.depends_on.length > 0 || m.used_by.length > 0) && (
                          <p className="tour-links small">
                            {m.depends_on.length > 0 && (
                              <span>
                                <span className="muted">Uses </span>
                                {m.depends_on
                                  .slice(0, 4)
                                  .map((d) => titles.get(d.id))
                                  .join(", ")}
                              </span>
                            )}
                            {m.used_by.length > 0 && (
                              <span>
                                <span className="muted">Used by </span>
                                {m.used_by
                                  .slice(0, 4)
                                  .map((d) => titles.get(d.id))
                                  .join(", ")}
                              </span>
                            )}
                          </p>
                        )}
                        {m.key_symbols.length > 0 && (
                          <p className="tour-symbols">
                            {m.key_symbols.map((s) => (
                              <SymbolLink key={`${s.path}:${s.qualname}`} sym={s} onOpen={setPeek} />
                            ))}
                          </p>
                        )}
                        <details className="tour-files">
                          <summary className="small muted">Files</summary>
                          <ul className="mono">
                            {m.files.map((f) => (
                              <li key={f}>
                                <button className="tour-path" onClick={() => onOpenFile(f)}>
                                  {f}
                                </button>
                              </li>
                            ))}
                          </ul>
                        </details>
                      </article>
                    ))}
                  </div>
                </section>
              </>
            )}
          </div>
        </div>
      </section>

      {peek && <SourcePeek repo={repo} citation={peek} sources={[]} onClose={closePeek} />}
    </div>
  );
}
