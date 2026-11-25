import { BrainCircuit, Cpu, GitBranch, Plus, RefreshCw, Trash2, X } from "lucide-react";
import { type FormEvent, useState } from "react";
import { relativeTime } from "../lib/format";
import { BUSY_STATUSES, type Health, type Repo } from "../lib/types";
import { ProgressBar, StatusBadge } from "./StatusBadge";

interface Props {
  repos: Repo[];
  loading: boolean;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onIndex: (url: string, force: boolean) => Promise<void>;
  onDelete: (repo: Repo) => void;
  onReindex: (repo: Repo) => void;
  open: boolean;
  onClose: () => void;
  disabled: boolean;
  health: Health | null;
}

const PROVIDER_LABELS: Record<string, string> = { ollama: "Ollama (local)", gemini: "Gemini" };

const URL_PATTERN = /^(https?:\/\/)?(www\.)?github\.com\/[\w.-]+\/[\w.-]+/i;

export function Sidebar({ repos, loading, selectedId, onSelect, onIndex, onDelete, onReindex, open, onClose, disabled, health }: Props) {
  const [url, setUrl] = useState("");
  const [force, setForce] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!URL_PATTERN.test(url.trim())) {
      setError("Enter a GitHub URL like https://github.com/owner/repo");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await onIndex(url.trim(), force);
      setUrl("");
      setForce(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <div className="brand">
        <BrainCircuit size={22} />
        <span>Codebase Intelligence</span>
        <button className="icon-button sidebar-close" onClick={onClose} aria-label="Close sidebar">
          <X size={18} />
        </button>
      </div>

      <form className="index-form" onSubmit={submit}>
        <label htmlFor="repo-url">Add a GitHub repository</label>
        <input
          id="repo-url"
          type="text"
          inputMode="url"
          autoComplete="off"
          spellCheck={false}
          placeholder="https://github.com/owner/repo"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          disabled={disabled}
        />
        <label className="checkbox">
          <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} disabled={disabled} />
          Re-index if it already exists
        </label>
        <button className="button primary" type="submit" disabled={disabled || submitting || !url.trim()}>
          <Plus size={16} /> {submitting ? "Starting…" : "Index repository"}
        </button>
        {error && <p className="form-error">{error}</p>}
      </form>

      <div className="repo-list-header">
        <span>Repositories</span>
        <span className="muted">{repos.length || ""}</span>
      </div>
      <nav className="repo-list" aria-label="Indexed repositories">
        {loading && <p className="muted small pad">Loading…</p>}
        {!loading && repos.length === 0 && <p className="muted small pad">Nothing indexed yet. Add a repository above to get started.</p>}
        {repos.map((repo) => {
          const busy = BUSY_STATUSES.includes(repo.status);
          return (
            <div
              key={repo.id}
              className={`repo-item ${repo.id === selectedId ? "active" : ""}`}
              onClick={() => onSelect(repo.id)}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSelect(repo.id)}
              role="button"
              tabIndex={0}
              aria-current={repo.id === selectedId}
            >
              <div className="repo-item-top">
                <GitBranch size={14} className="muted" />
                <span className="repo-name" title={repo.full_name}>
                  <span className="muted">{repo.owner}/</span>
                  {repo.name}
                </span>
              </div>
              <div className="repo-item-meta">
                <StatusBadge repo={repo} />
                <span className="muted small">{busy ? progressText(repo) : relativeTime(repo.indexed_at ?? repo.updated_at)}</span>
                <span className="repo-actions">
                  <button
                    className="icon-button"
                    title="Re-index"
                    aria-label={`Re-index ${repo.full_name}`}
                    disabled={busy || disabled}
                    onClick={(e) => {
                      e.stopPropagation();
                      onReindex(repo);
                    }}
                  >
                    <RefreshCw size={14} />
                  </button>
                  <button
                    className="icon-button danger"
                    title="Delete index"
                    aria-label={`Delete ${repo.full_name}`}
                    disabled={busy}
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(repo);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                </span>
              </div>
              <ProgressBar repo={repo} />
            </div>
          );
        })}
      </nav>

      {health && (
        <footer className="sidebar-footer" title={`Embeddings: ${health.embedding_model}`}>
          <Cpu size={14} />
          <span>
            {PROVIDER_LABELS[health.provider] ?? health.provider} · <span className="mono">{health.generation_model}</span>
          </span>
          <span className={`dot ${health.llm_configured ? "ok" : "bad"}`} aria-label={health.llm_configured ? "available" : "unavailable"} />
        </footer>
      )}
    </aside>
  );
}

function progressText(repo: Repo): string {
  if (repo.status === "embedding" && repo.progress_total) return `${repo.progress_done}/${repo.progress_total} chunks`;
  return "";
}
