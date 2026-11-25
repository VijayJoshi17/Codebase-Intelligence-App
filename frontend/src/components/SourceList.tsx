import { ChevronRight, ExternalLink, FileCode2 } from "lucide-react";
import { useState } from "react";
import type { Source } from "../lib/types";
import { CodeBlock } from "./CodeBlock";

const MATCH_LABELS: Record<Source["match"], string> = {
  hybrid: "semantic + keyword",
  semantic: "semantic",
  keyword: "keyword",
  related: "related file",
};

/** Collapsible list of the code chunks an answer was grounded on. */
export function SourceList({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;
  const files = new Set(sources.map((s) => s.path)).size;

  return (
    <div className="sources">
      <button className="sources-toggle" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <ChevronRight size={14} className={`chevron ${open ? "rotated" : ""}`} />
        {sources.length} sources from {files} file{files === 1 ? "" : "s"}
      </button>
      {open && (
        <ul className="source-items">
          {sources.map((source) => (
            <SourceItem key={source.id} source={source} />
          ))}
        </ul>
      )}
    </div>
  );
}

function SourceItem({ source }: { source: Source }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <li className="source-item">
      <div className="source-head">
        <button className="source-path" onClick={() => setExpanded((v) => !v)} aria-expanded={expanded}>
          <FileCode2 size={14} />
          <span className="mono">
            {source.path}
            <span className="muted">
              :{source.start_line}-{source.end_line}
            </span>
          </span>
          {source.symbol && <span className="symbol">{source.symbol}</span>}
        </button>
        <span className={`match match-${source.match}`}>{MATCH_LABELS[source.match]}</span>
        {source.similarity !== null && (
          <span className="muted small" title="Cosine similarity to your question">
            {Math.round(source.similarity * 100)}%
          </span>
        )}
        <a className="icon-button" href={source.url} target="_blank" rel="noreferrer noopener" title="Open on GitHub" aria-label="Open on GitHub">
          <ExternalLink size={14} />
        </a>
      </div>
      {expanded && <CodeBlock code={source.snippet} language={source.language} startLine={source.start_line} maxHeight={360} />}
    </li>
  );
}
