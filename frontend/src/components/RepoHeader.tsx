import { ExternalLink } from "lucide-react";
import { compactNumber, languageColor, languageLabel } from "../lib/format";
import type { Repo } from "../lib/types";

/** Repository title, GitHub link, headline stats and a language breakdown bar. */
export function RepoHeader({ repo }: { repo: Repo }) {
  const languages = Object.entries(repo.languages);
  const total = languages.reduce((sum, [, n]) => sum + n, 0) || 1;
  const top = languages.slice(0, 6);

  return (
    <header className="repo-header">
      <div className="repo-title-row">
        <h1>
          <span className="muted">{repo.owner} / </span>
          {repo.name}
        </h1>
        <a className="button ghost small" href={repo.url} target="_blank" rel="noreferrer noopener">
          GitHub <ExternalLink size={14} />
        </a>
      </div>
      <div className="stats">
        <Stat label="Files" value={compactNumber(repo.file_count)} />
        <Stat label="Chunks" value={compactNumber(repo.chunk_count)} />
        <Stat label="Import links" value={compactNumber(repo.edge_count)} />
        {repo.commit && <Stat label={repo.branch ?? "Commit"} value={repo.commit.slice(0, 7)} mono />}
      </div>
      {top.length > 0 && (
        <div className="lang-breakdown">
          <div className="lang-bar" aria-hidden>
            {languages.map(([lang, n]) => (
              <span key={lang} style={{ width: `${(n / total) * 100}%`, background: languageColor(lang) }} title={`${languageLabel(lang)}: ${n} files`} />
            ))}
          </div>
          <ul className="lang-legend">
            {top.map(([lang, n]) => (
              <li key={lang}>
                <span className="dot" style={{ background: languageColor(lang) }} />
                {languageLabel(lang)} <span className="muted">{Math.round((n / total) * 100)}%</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </header>
  );
}

function Stat({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="stat">
      <span className={`stat-value ${mono ? "mono" : ""}`}>{value}</span>
      <span className="stat-label">{label}</span>
    </div>
  );
}
