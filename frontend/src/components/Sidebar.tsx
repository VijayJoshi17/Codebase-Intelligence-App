import { Monitor, Moon, RefreshCw, Sun, Trash2, X } from "lucide-react";
import { type FormEvent, useState } from "react";
import { relativeTime, STATUS_LABELS } from "../lib/format";
import { type ThemeMode, useThemeMode } from "../lib/theme";
import type { Health, Repo } from "../lib/types";
import { LogoMark } from "./Logo";
import { isBusy, ProgressLine, progressPercent, StatusDot } from "./StatusBadge";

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

const REPO_URL_PATTERN = /^(https?:\/\/)?(www\.)?github\.com\/[\w.-]+\/[\w.-]+/i;
const SHORTHAND_PATTERN = /^[\w.-]+\/[\w.-]+$/;

/** Accepts `https://github.com/owner/repo`, `github.com/owner/repo` or just `owner/repo`. */
export function toRepoUrl(value: string): string | null {
  const v = value.trim();
  if (SHORTHAND_PATTERN.test(v)) return `https://github.com/${v}`;
  return REPO_URL_PATTERN.test(v) ? v : null;
}
const PROVIDER_LABELS: Record<string, string> = { ollama: "Ollama", gemini: "Gemini", openrouter: "OpenRouter" };

export function Sidebar({ repos, loading, selectedId, onSelect, onIndex, onDelete, onReindex, open, onClose, disabled, health }: Props) {
  const [url, setUrl] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const value = toRepoUrl(url);
    if (!value) {
      setError(url.trim() ? "Use owner/repo or a github.com URL" : "Enter a repository, like pallets/flask");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await onIndex(value, false);
      setUrl("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className={`sidebar${open ? " open" : ""}`}>
      <div className="brand">
        <LogoMark />
        <span className="brand-name">Codebase Intelligence</span>
        <button className="icon-button sidebar-close" onClick={onClose} aria-label="Close sidebar">
          <X size={16} />
        </button>
      </div>

      <form className="add-repo" onSubmit={submit}>
        <input
          type="text"
          inputMode="url"
          autoComplete="off"
          spellCheck={false}
          placeholder="owner/repo"
          value={url}
          onChange={(e) => {
            setUrl(e.target.value);
            setError(null);
          }}
          disabled={disabled}
          aria-label="GitHub repository URL"
        />
        <button className="button primary" type="submit" disabled={disabled || submitting}>
          {submitting ? "Starting" : "Index"}
        </button>
        {error && <p className="field-error">{error}</p>}
      </form>

      <div className="nav-label">
        <span>Repositories</span>
        {repos.length > 0 && <span className="mono muted">{repos.length}</span>}
      </div>
      <nav className="repo-list" aria-label="Repositories">
        {loading && <p className="nav-empty">Loading</p>}
        {!loading && repos.length === 0 && <p className="nav-empty">No repositories yet</p>}
        {repos.map((repo) => {
          const busy = isBusy(repo);
          const pct = progressPercent(repo);
          const meta = repo.status === "failed" ? "Failed" : busy ? (pct !== null ? `${pct}%` : STATUS_LABELS[repo.status]) : relativeTime(repo.indexed_at ?? repo.updated_at);
          return (
            <div
              key={repo.id}
              className={`repo-row${repo.id === selectedId ? " active" : ""}`}
              onClick={() => onSelect(repo.id)}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onSelect(repo.id))}
              role="button"
              tabIndex={0}
              aria-current={repo.id === selectedId ? "page" : undefined}
              title={repo.full_name}
            >
              <StatusDot repo={repo} />
              <span className="repo-row-name">
                <span className="muted">{repo.owner}/</span>
                {repo.name}
              </span>
              <span className={`repo-row-meta mono${repo.status === "failed" ? " negative" : ""}`}>{meta}</span>
              <span className="repo-row-actions">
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
                  className="icon-button"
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
              <ProgressLine repo={repo} />
            </div>
          );
        })}
      </nav>

      <footer className="sidebar-footer">
        {health && (
          <span className="footer-llm" title={`${health.generation_model} · Embeddings: ${health.embedding_model}`}>
            <span className={`status-dot ${health.llm_configured ? "ready" : "failed"}`} aria-hidden />
            <span className="footer-provider">{PROVIDER_LABELS[health.provider] ?? health.provider}</span>
            <span className="mono muted footer-model">{health.generation_model}</span>
          </span>
        )}
        <ThemeSwitch />
      </footer>
    </aside>
  );
}

const THEME_OPTIONS: { mode: ThemeMode; label: string; Icon: typeof Sun }[] = [
  { mode: "system", label: "System", Icon: Monitor },
  { mode: "light", label: "Light", Icon: Sun },
  { mode: "dark", label: "Dark", Icon: Moon },
];

function ThemeSwitch() {
  const [mode, setMode] = useThemeMode();
  return (
    <div className="segmented small theme-switch" role="radiogroup" aria-label="Theme">
      {THEME_OPTIONS.map(({ mode: option, label, Icon }) => (
        <button
          key={option}
          role="radio"
          aria-checked={mode === option}
          aria-label={`${label} theme`}
          title={`${label} theme`}
          className={mode === option ? "active" : ""}
          onClick={() => setMode(option)}
        >
          <Icon size={14} />
        </button>
      ))}
    </div>
  );
}
