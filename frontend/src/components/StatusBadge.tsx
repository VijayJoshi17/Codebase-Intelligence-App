import { STATUS_LABELS } from "../lib/format";
import { BUSY_STATUSES, type Repo } from "../lib/types";

export function StatusBadge({ repo }: { repo: Repo }) {
  const busy = BUSY_STATUSES.includes(repo.status);
  return (
    <span className={`badge badge-${busy ? "busy" : repo.status}`}>
      {busy && <span className="spinner" aria-hidden />}
      {STATUS_LABELS[repo.status] ?? repo.status}
    </span>
  );
}

export function ProgressBar({ repo }: { repo: Repo }) {
  if (!BUSY_STATUSES.includes(repo.status)) return null;
  const pct = repo.progress_total ? Math.round((repo.progress_done / repo.progress_total) * 100) : null;
  return (
    <div className="progress" role="progressbar" aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
      <div className={`progress-fill ${pct === null ? "indeterminate" : ""}`} style={pct !== null ? { width: `${pct}%` } : undefined} />
    </div>
  );
}
