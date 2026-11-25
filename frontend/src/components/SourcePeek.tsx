import { ExternalLink, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import type { Citation } from "../lib/highlight";
import type { Chunk, Repo, Source } from "../lib/types";
import { CodeBlock } from "./CodeBlock";

interface Props {
  repo: Repo;
  citation: Citation;
  sources: Source[];
  onClose: () => void;
}

/** Resolve a cited path (the model may shorten it) to a real indexed path. */
function resolvePath(path: string, sources: Source[]): string {
  const known = [...new Set(sources.map((s) => s.path))];
  return known.find((p) => p === path) ?? known.find((p) => p.endsWith("/" + path)) ?? path;
}

/** Side panel that shows the cited lines inside their surrounding code. */
export function SourcePeek({ repo, citation, sources, onClose }: Props) {
  const path = useMemo(() => resolvePath(citation.path, sources), [citation.path, sources]);
  const [chunks, setChunks] = useState<Chunk[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setChunks(null);
    setError(null);
    api
      .chunks(repo.id, path)
      .then((list) => !cancelled && setChunks(list))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, path]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const { shown, exact } = useMemo(() => {
    if (!chunks?.length) return { shown: [] as Chunk[], exact: false };
    const overlapping = chunks.filter((c) => c.end_line >= citation.start && c.start_line <= citation.end);
    if (overlapping.length) return { shown: overlapping, exact: true };
    const nearest = [...chunks].sort((a, b) => Math.abs(a.start_line - citation.start) - Math.abs(b.start_line - citation.start))[0];
    return { shown: [nearest], exact: false };
  }, [chunks, citation.start, citation.end]);

  const range = citation.start === citation.end ? `${citation.start}` : `${citation.start}–${citation.end}`;
  const githubUrl = `${repo.url}/blob/${repo.commit ?? "HEAD"}/${path}#L${citation.start}-L${citation.end}`;

  return (
    <aside className="peek" aria-label={`${path} lines ${range}`}>
      <header className="peek-header">
        <span className="peek-title mono">
          {path}
          <span className="accent-text">:{range}</span>
        </span>
        <a className="icon-button" href={githubUrl} target="_blank" rel="noreferrer noopener" title="Open on GitHub" aria-label="Open on GitHub">
          <ExternalLink size={16} />
        </a>
        <button className="icon-button" onClick={onClose} title="Close" aria-label="Close">
          <X size={16} />
        </button>
      </header>
      <div className="peek-body">
        {error && <p className="field-error">{error}</p>}
        {!chunks && !error && <p className="muted">Loading</p>}
        {chunks && chunks.length === 0 && (
          <p className="muted">
            This file isn't in the index.{" "}
            <a href={githubUrl} target="_blank" rel="noreferrer noopener">
              Open it on GitHub
            </a>
          </p>
        )}
        {chunks && chunks.length > 0 && !exact && <p className="muted small">Those lines aren't in the index. Showing the closest part of the file.</p>}
        {shown.map((chunk) => (
          <div key={chunk.id} className="peek-chunk">
            {chunk.symbol && <p className="chunk-meta mono">{chunk.symbol}</p>}
            <CodeBlock code={chunk.text} language={chunk.language} startLine={chunk.start_line} highlight={citation} />
          </div>
        ))}
      </div>
    </aside>
  );
}
