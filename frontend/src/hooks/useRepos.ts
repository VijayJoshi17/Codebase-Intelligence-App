import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { BUSY_STATUSES, type Repo } from "../lib/types";

const POLL_MS = 1500;
// The server re-indexes on new commits by itself, so the list is also refreshed now and then.
const IDLE_POLL_MS = 60_000;

/** Loads the repository list and keeps polling while any repo is being indexed. */
export function useRepos() {
  const [repos, setRepos] = useState<Repo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);

  const refresh = useCallback(async () => {
    try {
      const list = await api.listRepos();
      setRepos(list);
      setError(null);
      return list;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const anyBusy = repos.some((r) => BUSY_STATUSES.includes(r.status));

  useEffect(() => {
    void refresh();
    // Pick up changes made elsewhere (another tab, the API) when the user comes back.
    const onFocus = () => document.visibilityState === "visible" && void refresh();
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
    };
  }, [refresh]);

  useEffect(() => {
    const every = anyBusy ? POLL_MS : IDLE_POLL_MS;
    const tick = async () => {
      if (anyBusy || document.visibilityState === "visible") await refresh();
      timer.current = window.setTimeout(tick, every);
    };
    timer.current = window.setTimeout(tick, every);
    return () => window.clearTimeout(timer.current);
  }, [anyBusy, refresh]);

  const indexRepo = useCallback(
    async (url: string, force: boolean) => {
      const repo = await api.indexRepo(url, force);
      setRepos((current) => [repo, ...current.filter((r) => r.id !== repo.id)]);
      return repo;
    },
    [],
  );

  const deleteRepo = useCallback(async (id: string) => {
    await api.deleteRepo(id);
    setRepos((current) => current.filter((r) => r.id !== id));
  }, []);

  return { repos, loading, error, refresh, indexRepo, deleteRepo };
}
