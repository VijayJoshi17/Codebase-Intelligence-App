import { AlertTriangle, BrainCircuit, FolderTree, Menu, MessageSquare, Network, RefreshCw } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { ChatPanel } from "./components/ChatPanel";
import { ExplorerPanel } from "./components/ExplorerPanel";
import { RepoHeader } from "./components/RepoHeader";
import { Sidebar } from "./components/Sidebar";
import { ProgressBar, StatusBadge } from "./components/StatusBadge";
import { useRepos } from "./hooks/useRepos";
import { api } from "./lib/api";
import { STATUS_LABELS } from "./lib/format";
import type { Health, Repo } from "./lib/types";

// vis-network is large, so the graph tab is loaded on demand.
const GraphPanel = lazy(() => import("./components/GraphPanel").then((m) => ({ default: m.GraphPanel })));

type Tab = "chat" | "graph" | "explorer";
const TABS: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "graph", label: "Dependency graph", icon: Network },
  { id: "explorer", label: "Chunk explorer", icon: FolderTree },
];

/** Location hash is `#/<repo-id>/<tab>` so a refresh or shared link reopens the same view. */
function readHash(): { repoId: string | null; tab: Tab } {
  const [, repoId, tab] = window.location.hash.split("/");
  return { repoId: repoId ? decodeURIComponent(repoId) : null, tab: TABS.some((t) => t.id === tab) ? (tab as Tab) : "chat" };
}

export default function App() {
  const { repos, loading, error, refresh, indexRepo, deleteRepo } = useRepos();
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [{ repoId, tab }, setRoute] = useState(readHash);
  const [explorerPath, setExplorerPath] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const checkHealth = useCallback(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setHealthError(null);
      })
      .catch((e) => setHealthError(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(checkHealth, [checkHealth]);

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((next: { repoId: string | null; tab?: Tab }) => {
    const nextTab = next.tab ?? "chat";
    window.location.hash = next.repoId ? `/${encodeURIComponent(next.repoId)}/${nextTab}` : "";
    setRoute({ repoId: next.repoId, tab: nextTab });
  }, []);

  // Fall back to the most recent repo when nothing (or something stale) is selected.
  useEffect(() => {
    if (loading) return;
    if (!repoId || !repos.some((r) => r.id === repoId)) {
      if (repos[0]) navigate({ repoId: repos[0].id, tab });
      else if (repoId) navigate({ repoId: null });
    }
  }, [loading, repos, repoId, tab, navigate]);

  useEffect(() => setExplorerPath(null), [repoId]);

  const selected = useMemo(() => repos.find((r) => r.id === repoId) ?? null, [repos, repoId]);

  const handleIndex = async (url: string, force: boolean) => {
    const repo = await indexRepo(url, force);
    navigate({ repoId: repo.id });
    setSidebarOpen(false);
  };

  const handleDelete = async (repo: Repo) => {
    if (!window.confirm(`Delete the index for ${repo.full_name}? You can re-index it later.`)) return;
    try {
      await deleteRepo(repo.id);
    } catch (e) {
      window.alert(e instanceof Error ? e.message : String(e));
    }
  };

  const handleReindex = async (repo: Repo) => {
    try {
      await indexRepo(repo.url, true);
      navigate({ repoId: repo.id, tab });
    } catch (e) {
      window.alert(e instanceof Error ? e.message : String(e));
    }
  };

  const openFile = useCallback(
    (path: string) => {
      setExplorerPath(path);
      if (repoId) navigate({ repoId, tab: "explorer" });
    },
    [repoId, navigate],
  );

  const llmMissing = health && !health.llm_configured;

  return (
    <div className="layout">
      <Sidebar
        repos={repos}
        loading={loading}
        selectedId={repoId}
        onSelect={(id) => {
          navigate({ repoId: id, tab });
          setSidebarOpen(false);
        }}
        onIndex={handleIndex}
        onDelete={handleDelete}
        onReindex={handleReindex}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        disabled={!!llmMissing}
        health={health}
      />
      {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}

      <main className="main">
        <div className="topbar">
          <button className="icon-button menu-button" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">
            <Menu size={18} />
          </button>
          {selected && <span className="topbar-title">{selected.full_name}</span>}
        </div>

        {(healthError || error) && (
          <div className="banner error">
            <AlertTriangle size={16} />
            Cannot reach the API server ({healthError ?? error}). Is the backend running on port 8000?
            <button
              className="button small"
              onClick={() => {
                checkHealth();
                void refresh();
              }}
            >
              Retry
            </button>
          </div>
        )}
        {llmMissing && (
          <div className="banner warning">
            <AlertTriangle size={16} />
            <span>{health.llm_message ?? "The language model provider is not available."}</span>
            <button className="button small" onClick={checkHealth}>
              Check again
            </button>
          </div>
        )}

        {!selected ? (
          <Welcome />
        ) : selected.status !== "ready" ? (
          <RepoStatusView repo={selected} onRetry={() => void handleReindex(selected)} />
        ) : (
          <>
            <RepoHeader repo={selected} />
            {selected.needs_reindex && (
              <div className="banner warning">
                <AlertTriangle size={16} />
                <span>
                  This repository was indexed with <code>{selected.embedding_model}</code>. The server now uses a different embedding model, so re-index it to
                  chat.
                </span>
                <button className="button small" onClick={() => void handleReindex(selected)} disabled={!!llmMissing}>
                  Re-index
                </button>
              </div>
            )}
            <div className="tabs" role="tablist">
              {TABS.map(({ id, label, icon: Icon }) => (
                <button key={id} role="tab" aria-selected={tab === id} className={`tab ${tab === id ? "active" : ""}`} onClick={() => navigate({ repoId: selected.id, tab: id })}>
                  <Icon size={15} /> {label}
                </button>
              ))}
            </div>
            <div className="tab-body">
              {tab === "chat" && <ChatPanel repo={selected} />}
              {tab === "graph" && (
                <Suspense fallback={<p className="muted pad">Loading graph…</p>}>
                  <GraphPanel repo={selected} onOpenFile={openFile} />
                </Suspense>
              )}
              {tab === "explorer" && <ExplorerPanel repo={selected} selectedPath={explorerPath} onSelectPath={setExplorerPath} />}
            </div>
          </>
        )}
      </main>
    </div>
  );
}

function Welcome() {
  return (
    <div className="welcome">
      <BrainCircuit size={44} className="accent" />
      <h1>Understand any codebase</h1>
      <p className="muted">
        Paste a GitHub repository URL in the sidebar. It's cloned, split into functions and classes, embedded, and linked into a dependency graph. Then ask
        questions in plain English.
      </p>
      <ol className="steps">
        <li>
          <strong>Index</strong> a repo, e.g. <code>https://github.com/pallets/flask</code>
        </li>
        <li>
          <strong>Ask</strong> things like “Where is routing implemented?”
        </li>
        <li>
          <strong>Explore</strong> the dependency graph and the exact chunks used to answer
        </li>
      </ol>
    </div>
  );
}

function RepoStatusView({ repo, onRetry }: { repo: Repo; onRetry: () => void }) {
  const failed = repo.status === "failed";
  return (
    <div className="status-view">
      <h2>
        <span className="muted">{repo.owner} / </span>
        {repo.name}
      </h2>
      <StatusBadge repo={repo} />
      {failed ? (
        <>
          <p className="form-error">{repo.message ?? "Indexing failed."}</p>
          <button className="button primary" onClick={onRetry}>
            <RefreshCw size={16} /> Try again
          </button>
        </>
      ) : (
        <>
          <p className="muted">
            {STATUS_LABELS[repo.status]}
            {repo.status === "embedding" && repo.progress_total ? ` — ${repo.progress_done} of ${repo.progress_total} chunks` : "…"}
          </p>
          <div className="status-progress">
            <ProgressBar repo={repo} />
          </div>
          {repo.file_count > 0 && <p className="muted small">{repo.file_count} files found</p>}
        </>
      )}
    </div>
  );
}
