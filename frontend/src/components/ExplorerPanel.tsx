import { ExternalLink, FileCode2, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { languageColor } from "../lib/format";
import type { Chunk, Repo, RepoFile } from "../lib/types";
import { CodeBlock } from "./CodeBlock";

interface Props {
  repo: Repo;
  selectedPath: string | null;
  onSelectPath: (path: string) => void;
}

/** Browse indexed files and see exactly how each was chunked for retrieval. */
export function ExplorerPanel({ repo, selectedPath, onSelectPath }: Props) {
  const [files, setFiles] = useState<RepoFile[] | null>(null);
  const [chunks, setChunks] = useState<Chunk[] | null>(null);
  const [filter, setFilter] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setFiles(null);
    api
      .files(repo.id)
      .then((list) => !cancelled && setFiles(list))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, repo.indexed_at]);

  // Default to the first file once the list arrives.
  useEffect(() => {
    if (files?.length && !selectedPath) onSelectPath(files[0].path);
  }, [files, selectedPath, onSelectPath]);

  useEffect(() => {
    if (!selectedPath) return;
    let cancelled = false;
    setChunks(null);
    api
      .chunks(repo.id, selectedPath)
      .then((list) => !cancelled && setChunks(list))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, selectedPath]);

  const grouped = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const groups = new Map<string, RepoFile[]>();
    for (const file of files ?? []) {
      if (q && !file.path.toLowerCase().includes(q)) continue;
      const slash = file.path.lastIndexOf("/");
      const dir = slash === -1 ? "/" : file.path.slice(0, slash);
      groups.set(dir, [...(groups.get(dir) ?? []), file]);
    }
    return [...groups.entries()].sort(([a], [b]) => (a === "/" ? -1 : b === "/" ? 1 : a.localeCompare(b)));
  }, [files, filter]);

  const fileUrl = selectedPath ? `${repo.url}/blob/${repo.commit ?? "HEAD"}/${selectedPath}` : null;

  return (
    <section className="explorer">
      <div className="file-pane">
        <div className="search">
          <Search size={14} />
          <input placeholder={`Filter ${files?.length ?? ""} files…`} value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter files" />
        </div>
        <div className="file-list">
          {!files && !error && <p className="muted small pad">Loading files…</p>}
          {grouped.map(([dir, list]) => (
            <div key={dir} className="file-group">
              <div className="file-dir mono">{dir}</div>
              {list.map((file) => (
                <button
                  key={file.path}
                  className={`file-item ${file.path === selectedPath ? "active" : ""}`}
                  onClick={() => onSelectPath(file.path)}
                  title={file.path}
                >
                  <span className="dot" style={{ background: languageColor(file.language) }} />
                  <span className="file-name">{file.path.split("/").pop()}</span>
                  <span className="muted small">{file.chunk_count}</span>
                </button>
              ))}
            </div>
          ))}
          {files && grouped.length === 0 && <p className="muted small pad">No files match “{filter}”.</p>}
        </div>
      </div>

      <div className="chunk-pane">
        {error && <p className="form-error pad">{error}</p>}
        {selectedPath && (
          <div className="chunk-pane-header">
            <FileCode2 size={16} />
            <span className="mono">{selectedPath}</span>
            <span className="muted small">{chunks ? `${chunks.length} chunk${chunks.length === 1 ? "" : "s"}` : ""}</span>
            {fileUrl && (
              <a className="icon-button" href={fileUrl} target="_blank" rel="noreferrer noopener" title="Open on GitHub" aria-label="Open on GitHub">
                <ExternalLink size={14} />
              </a>
            )}
          </div>
        )}
        {selectedPath && !chunks && !error && <p className="muted pad">Loading chunks…</p>}
        <ol className="chunk-list">
          {chunks?.map((chunk, i) => (
            <li key={chunk.id} className="chunk">
              <div className="chunk-meta">
                <span className="chunk-index">#{i + 1}</span>
                <span className={`kind kind-${chunk.kind}`}>{chunk.kind}</span>
                {chunk.symbol && <span className="symbol mono">{chunk.symbol}</span>}
                <span className="muted small">
                  lines {chunk.start_line}–{chunk.end_line}
                </span>
              </div>
              <CodeBlock code={chunk.text} language={chunk.language} startLine={chunk.start_line} />
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
