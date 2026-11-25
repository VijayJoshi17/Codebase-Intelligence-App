import { ChevronRight } from "lucide-react";
import { useState } from "react";
import type { Citation } from "../lib/highlight";
import type { Source } from "../lib/types";

const MATCH_LABELS: Record<Source["match"], string> = {
  hybrid: "meaning + name",
  semantic: "meaning",
  keyword: "name",
  related: "imported",
};

const basename = (path: string) => path.split("/").pop() ?? path;

interface Props {
  sources: Source[];
  onOpen: (citation: Citation) => void;
  active?: Citation | null;
}

/** The chunks an answer was built from: a one-line summary that expands into a list. */
export function SourceList({ sources, onOpen, active }: Props) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;
  const files = [...new Set(sources.map((s) => s.path))];
  const preview = files.slice(0, 3).map(basename).join(", ");

  return (
    <div className={`sources${open ? " open" : ""}`}>
      <button className="sources-summary" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <ChevronRight size={14} className="chevron" />
        <span>
          {sources.length} sources
          <span className="muted">
            {" "}
            · {preview}
            {files.length > 3 ? ` +${files.length - 3}` : ""}
          </span>
        </span>
      </button>
      {open && (
        <ul className="source-rows">
          {sources.map((s) => {
            const isActive = active && active.path === s.path && active.start === s.start_line && active.end === s.end_line;
            return (
              <li key={s.id}>
                <button className={`source-row${isActive ? " active" : ""}`} onClick={() => onOpen({ path: s.path, start: s.start_line, end: s.end_line })}>
                  <span className="source-path mono">
                    {s.path}
                    <span className="muted">
                      :{s.start_line}–{s.end_line}
                    </span>
                  </span>
                  <span className="source-symbol mono muted">{s.symbol ?? ""}</span>
                  <span className="source-match muted">{MATCH_LABELS[s.match]}</span>
                  <span className="source-score mono muted" title="Similarity to your question">
                    {s.similarity !== null ? s.similarity.toFixed(2) : "–"}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
