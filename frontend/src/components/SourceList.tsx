import { ChevronRight } from "lucide-react";
import { useState } from "react";
import type { Citation } from "../lib/highlight";
import type { Module, Source } from "../lib/types";

const MATCH_LABELS: Record<Source["match"], string> = {
  hybrid: "meaning + name",
  semantic: "meaning",
  keyword: "name",
  graph: "call graph",
  related: "imports",
  agent: "read by agent",
};

const basename = (path: string) => path.split("/").pop() ?? path;

interface Props {
  sources: Source[];
  modules?: Module[];
  onOpen: (citation: Citation) => void;
  active?: Citation | null;
}

/** What an answer was built from: code chunks plus module summaries, as a one-line summary that expands. */
export function SourceList({ sources, modules = [], onOpen, active }: Props) {
  const [open, setOpen] = useState(false);
  if (!sources.length && !modules.length) return null;
  const files = [...new Set(sources.map((s) => s.path))];
  const preview = files.slice(0, 3).map(basename).join(", ");
  const viaGraph = sources.filter((s) => s.match === "graph").length;

  return (
    <div className={`sources${open ? " open" : ""}`}>
      <button className="sources-summary" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <ChevronRight size={14} className="chevron" />
        <span>
          {sources.length} {sources.length === 1 ? "source" : "sources"}
          {modules.length > 0 && ` · ${modules.length} ${modules.length === 1 ? "module" : "modules"}`}
          <span className="muted">
            {" "}
            · {preview}
            {files.length > 3 ? ` +${files.length - 3}` : ""}
            {viaGraph > 0 && ` · ${viaGraph} via call graph`}
          </span>
        </span>
      </button>
      {open && (
        <div className="sources-body">
          {modules.length > 0 && (
            <>
              <p className="sources-label">Module summaries</p>
              <ul className="module-rows">
                {modules.map((m) => (
                  <li key={m.id} className="module-row">
                    <p className="module-title">
                      {m.title} <span className="mono muted">{m.files.length} files</span>
                    </p>
                    <p className="module-summary">{m.summary}</p>
                  </li>
                ))}
              </ul>
              <p className="sources-label">Code</p>
            </>
          )}
          <ul className="source-rows">
            {sources.map((s) => {
              const isActive = active && active.path === s.path && active.start === s.start_line && active.end === s.end_line;
              return (
                <li key={s.id}>
                  <button
                    className={`source-row${isActive ? " active" : ""}`}
                    onClick={() => onOpen({ path: s.path, start: s.start_line, end: s.end_line })}
                    title={s.note ?? undefined}
                  >
                    <span className="source-path mono">
                      {s.path}
                      <span className="muted">
                        :{s.start_line}–{s.end_line}
                      </span>
                    </span>
                    <span className="source-symbol mono muted">{s.match === "graph" && s.note ? s.note : (s.symbol ?? "")}</span>
                    <span className={`source-match${s.match === "graph" ? " graph" : " muted"}`}>{MATCH_LABELS[s.match]}</span>
                    <span className="source-score mono muted" title="Similarity to your question">
                      {s.similarity !== null ? s.similarity.toFixed(2) : "–"}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
