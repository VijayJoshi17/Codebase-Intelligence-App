import { AlertTriangle, Menu, RefreshCw } from "lucide-react";
import { type CSSProperties, lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { ChatPanel } from "./components/ChatPanel";
import { ExplorerPanel } from "./components/ExplorerPanel";
import { ImpactPanel } from "./components/ImpactPanel";
import { IndexingView } from "./components/IndexingView";
import { LogoMark } from "./components/Logo";
import { RepoHeader, type Tab, TABS } from "./components/RepoHeader";
import { Sidebar } from "./components/Sidebar";
import { SidebarResizer, useSidebarWidth } from "./components/SidebarResizer";
import { TourPanel } from "./components/TourPanel";
import { progressPercent } from "./components/StatusBadge";
import { Welcome } from "./components/Welcome";
import { useRepos } from "./hooks/useRepos";
import { api } from "./lib/api";
import { STATUS_LABELS } from "./lib/format";
import type { Health, Repo } from "./lib/types";

// vis-network is large, so the graph view is loaded on demand.
const GraphPanel = lazy(() => import("./components/GraphPanel").then((m) => ({ default: m.GraphPanel })));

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
  const [sidebarWidth, setSidebarWidth] = useSidebarWidth();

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
    if (!window.confirm(`Delete the index for ${repo.full_name}? You can index it again later.`)) return;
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

  const setAutoUpdate = async (repo: Repo, on: boolean) => {
    try {
      await api.setAutoUpdate(repo.id, on);
      await refresh();
    } catch (e) {
      window.alert(e instanceof Error ? e.message : String(e));
    }
  };

  const [checking, setChecking] = useState(false);
  const [checkNote, setCheckNote] = useState<string | null>(null);
  const checkForUpdates = async (repo: Repo) => {
    setChecking(true);
    setCheckNote(null);
    try {
      const result = await api.checkForUpdates(repo.id);
      setCheckNote(
        result.reason === "updated"
          ? null
          : result.reason === "up-to-date"
            ? "Up to date with GitHub"
            : result.reason === "unreachable"
              ? "Couldn't reach GitHub"
              : null,
      );
      await refresh();
    } catch (e) {
      setCheckNote(e instanceof Error ? e.message : String(e));
    } finally {
      setChecking(false);
    }
  };
  useEffect(() => setCheckNote(null), [repoId]);
  useEffect(() => {
    if (!checkNote) return;
    const t = window.setTimeout(() => setCheckNote(null), 4000);
    return () => window.clearTimeout(t);
  }, [checkNote]);

  const llmMissing = !!health && !health.llm_configured;

  return (
    <div className="layout" style={{ "--sidebar-width": `${sidebarWidth}px` } as CSSProperties}>
      <SidebarResizer width={sidebarWidth} onResize={setSidebarWidth} />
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
        disabled={llmMissing}
        health={health}
      />
      {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}

      <main className="main">
        <div className="mobile-bar">
          <button className="icon-button" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">
            <Menu size={18} />
          </button>
          <LogoMark size={18} />
          <span className="mobile-title">{selected ? selected.full_name : "Codebase Intelligence"}</span>
        </div>

        {(healthError || error) && (
          <div className="notice negative">
            <AlertTriangle size={16} />
            <span>Can't reach the API server on port 8000 ({healthError ?? error})</span>
            <button
              className="button secondary small"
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
          <div className="notice warning">
            <AlertTriangle size={16} />
            <span>{health?.llm_message ?? "The language model isn't available"}</span>
            <button className="button secondary small" onClick={checkHealth}>
              Check again
            </button>
          </div>
        )}

        {!selected ? (
          loading ? null : <Welcome onIndex={handleIndex} disabled={llmMissing} />
        ) : selected.status !== "ready" && !selected.indexed_at ? (
          <IndexingView repo={selected} onRetry={() => void handleReindex(selected)} disabled={llmMissing} />
        ) : (
          <>
            <RepoHeader
              repo={selected}
              tab={tab}
              onTab={(id) => navigate({ repoId: selected.id, tab: id })}
              onAutoUpdate={(on) => void setAutoUpdate(selected, on)}
              onCheck={() => void checkForUpdates(selected)}
              checking={checking}
              checkNote={checkNote}
            />
            {selected.updating && (
              <div className="notice">
                <RefreshCw size={16} className="spin" />
                <span>
                  Updating to the latest commit: {STATUS_LABELS[selected.status]?.toLowerCase() ?? selected.status}
                  {progressPercent(selected) !== null ? ` ${progressPercent(selected)}%` : ""}. Answers use the current index until it's done.
                </span>
              </div>
            )}
            {selected.status === "failed" && (
              <div className="notice warning">
                <AlertTriangle size={16} />
                <span>
                  The last update failed{selected.message ? `: ${selected.message}` : ""}. Answers still use the index of{" "}
                  <span className="mono">{selected.commit?.slice(0, 7)}</span>.
                </span>
                <button className="button secondary small" onClick={() => void handleReindex(selected)} disabled={llmMissing}>
                  Try again
                </button>
              </div>
            )}
            {selected.needs_reindex && (
              <div className="notice warning">
                <AlertTriangle size={16} />
                <span>
                  Indexed with <span className="mono">{selected.embedding_model}</span>, but the server now uses a different embedding model. Index it again to ask
                  questions.
                </span>
                <button className="button secondary small" onClick={() => void handleReindex(selected)} disabled={llmMissing}>
                  Index again
                </button>
              </div>
            )}
            <div className="view">
              {tab === "chat" && <ChatPanel repo={selected} />}
              {tab === "tour" && <TourPanel repo={selected} onOpenFile={openFile} />}
              {tab === "impact" && <ImpactPanel repo={selected} />}
              {tab === "graph" && (
                <Suspense fallback={<p className="muted inset">Loading graph</p>}>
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
