import { ArrowDownRight, ArrowUpLeft, Boxes, Map as MapIcon, Braces, ChevronRight, FileText, FolderTree, Search, type LucideIcon } from "lucide-react";
import { useState } from "react";
import type { Citation } from "../lib/highlight";
import type { AgentStep } from "../lib/types";

const ICONS: Record<string, LucideIcon> = {
  retrieve: Search,
  search_code: Search,
  find_symbol: Braces,
  read_symbol: FileText,
  read_code: FileText,
  get_callees: ArrowDownRight,
  get_callers: ArrowUpLeft,
  repo_map: MapIcon,
  list_modules: Boxes,
  list_files: FolderTree,
};

interface Props {
  steps: AgentStep[];
  /** True while the agent is still researching (before the answer starts). */
  live: boolean;
  onOpen: (citation: Citation) => void;
}

/** The agent's research in Deep mode: every tool call, live while it runs, collapsible afterwards. */
export function AgentTrace({ steps, live, onOpen }: Props) {
  const [open, setOpen] = useState(false);
  const expanded = live || open;
  const reads = steps.filter((s) => s.location).length;

  return (
    <div className={`trace${expanded ? " open" : ""}`}>
      {live ? (
        <p className="trace-summary live">
          <span className="status-dot busy" />
          Researching{steps.length > 0 && <span className="muted"> · {steps.length} {steps.length === 1 ? "step" : "steps"}</span>}
        </p>
      ) : (
        <button className="trace-summary" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          <ChevronRight size={14} className="chevron" />
          Researched in {steps.length} {steps.length === 1 ? "step" : "steps"}
          {reads > 0 && (
            <span className="muted">
              {" "}
              · read {reads} {reads === 1 ? "place" : "places"}
            </span>
          )}
        </button>
      )}
      {expanded && steps.length > 0 && (
        <ol className="trace-steps">
          {steps.map((step) => {
            const Icon = ICONS[step.tool] ?? Search;
            const content = (
              <>
                <Icon size={14} className="trace-icon" />
                <span className={`trace-title${step.error ? " negative" : ""}`}>{step.title}</span>
                {step.detail && <span className="trace-detail mono muted">{step.detail}</span>}
              </>
            );
            const loc = step.location;
            return (
              <li key={step.index}>
                {loc ? (
                  <button className="trace-step link-step" onClick={() => onOpen({ path: loc.path, start: loc.start, end: loc.end })} title="Show this code">
                    {content}
                  </button>
                ) : (
                  <div className="trace-step">{content}</div>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
