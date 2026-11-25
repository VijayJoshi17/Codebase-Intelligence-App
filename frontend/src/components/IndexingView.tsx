import { Check, RefreshCw } from "lucide-react";
import { formatNumber } from "../lib/format";
import type { Repo, RepoStatus } from "../lib/types";
import { ProgressLine } from "./StatusBadge";

const STEPS: { status: RepoStatus; label: string }[] = [
  { status: "cloning", label: "Clone" },
  { status: "scanning", label: "Read and split files" },
  { status: "embedding", label: "Embed chunks" },
];
const ORDER: RepoStatus[] = ["queued", "cloning", "scanning", "embedding", "ready"];

/** Shown while a repository is indexing, or when indexing failed. */
export function IndexingView({ repo, onRetry, disabled }: { repo: Repo; onRetry: () => void; disabled: boolean }) {
  const failed = repo.status === "failed";
  const current = ORDER.indexOf(repo.status);

  return (
    <div className="indexing">
      <h1>
        <span className="muted">{repo.owner} / </span>
        {repo.name}
      </h1>
      {failed ? (
        <>
          <p className="answer-error">{repo.message ?? "Indexing failed"}</p>
          <button className="button primary" onClick={onRetry} disabled={disabled}>
            <RefreshCw size={16} /> Try again
          </button>
        </>
      ) : (
        <ol className="steps">
          {STEPS.map((step) => {
            const index = ORDER.indexOf(step.status);
            const state = current > index ? "done" : current === index ? "current" : "todo";
            return (
              <li key={step.status} className={`step ${state}`}>
                <span className="step-mark">{state === "done" ? <Check size={14} /> : <span className="status-dot busy" />}</span>
                <span className="step-label">{step.label}</span>
                <span className="step-meta mono muted">
                  {step.status === "scanning" && repo.file_count > 0 && `${formatNumber(repo.file_count)} files`}
                  {step.status === "embedding" && repo.progress_total > 0 && `${formatNumber(repo.progress_done)} of ${formatNumber(repo.progress_total)}`}
                </span>
                {step.status === "embedding" && state === "current" && <ProgressLine repo={repo} />}
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
