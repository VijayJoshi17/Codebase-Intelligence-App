import { Compass, ExternalLink, FileText, GitPullRequest, MessageSquare, Network } from "lucide-react";
import { formatNumber, languageLabel } from "../lib/format";
import type { Repo } from "../lib/types";

export type Tab = "chat" | "tour" | "impact" | "graph" | "explorer";

export const TABS: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
  { id: "chat", label: "Ask", icon: MessageSquare },
  { id: "tour", label: "Tour", icon: Compass },
  { id: "impact", label: "Impact", icon: GitPullRequest },
  { id: "graph", label: "Graph", icon: Network },
  { id: "explorer", label: "Files", icon: FileText },
];

interface Props {
  repo: Repo;
  tab: Tab;
  onTab: (tab: Tab) => void;
}

/** Page header: repository name, quiet meta line and the view switcher. */
export function RepoHeader({ repo, tab, onTab }: Props) {
  const languages = Object.entries(repo.languages);
  const total = languages.reduce((sum, [, n]) => sum + n, 0) || 1;
  const main = languages[0];

  return (
    <header className="page-header">
      <div className="page-title">
        <h1>
          <span className="muted">{repo.owner} / </span>
          {repo.name}
        </h1>
        <p className="page-meta mono">
          {repo.branch && <span>{repo.branch}</span>}
          {repo.commit && <span>{repo.commit.slice(0, 7)}</span>}
          <span>{formatNumber(repo.file_count)} files</span>
          <span>{formatNumber(repo.chunk_count)} chunks</span>
          {repo.community_count > 0 && <span>{formatNumber(repo.community_count)} modules</span>}
          {repo.symbol_count > 0 && <span>{formatNumber(repo.symbol_count)} symbols</span>}
          {main && (
            <span>
              {languageLabel(main[0])} {Math.round((main[1] / total) * 100)}%
            </span>
          )}
        </p>
      </div>
      <div className="page-actions">
        <div className="segmented" role="tablist" aria-label="View">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "active" : ""} onClick={() => onTab(id)}>
              <Icon size={16} />
              {label}
            </button>
          ))}
        </div>
        <a className="icon-button" href={repo.url} target="_blank" rel="noreferrer noopener" title="Open on GitHub" aria-label="Open on GitHub">
          <ExternalLink size={16} />
        </a>
      </div>
    </header>
  );
}
