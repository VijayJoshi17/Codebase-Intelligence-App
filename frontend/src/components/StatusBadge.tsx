import { STATUS_LABELS } from "../lib/format";
import { BUSY_STATUSES, type Repo } from "../lib/types";

export function isBusy(repo: Repo): boolean {
  return BUSY_STATUSES.includes(repo.status);
}

/** Small status dot: neutral when ready, amber while working, red on failure. */
export function StatusDot({ repo }: { repo: Repo }) {
  const kind = repo.status === "failed" ? "failed" : isBusy(repo) ? "busy" : "ready";
  return <span className={`status-dot ${kind}`} role="img" aria-label={STATUS_LABELS[repo.status] ?? repo.status} />;
}

export function progressPercent(repo: Repo): number | null {
  if ((repo.status !== "embedding" && repo.status !== "graphing") || !repo.progress_total) return null;
  return Math.round((repo.progress_done / repo.progress_total) * 100);
}

export function ProgressLine({ repo }: { repo: Repo }) {
  const pct = progressPercent(repo);
  if (pct === null) return null;
  return (
    <div className="progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <div className="progress-fill" style={{ transform: `scaleX(${pct / 100})` }} />
    </div>
  );
}
