import { Maximize2, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { DataSet, Network } from "vis-network/standalone";
import { api } from "../lib/api";
import { languageColor, languageLabel } from "../lib/format";
import type { GraphData, Repo } from "../lib/types";

interface Props {
  repo: Repo;
  onOpenFile: (path: string) => void;
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Interactive file dependency graph (who imports whom). */
export function GraphPanel({ repo, onOpenFile }: Props) {
  const [data, setData] = useState<GraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [includeIsolated, setIncludeIsolated] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const container = useRef<HTMLDivElement>(null);
  const network = useRef<Network | null>(null);

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setError(null);
    setSelected(null);
    api
      .graph(repo.id, includeIsolated)
      .then((graph) => !cancelled && setData(graph))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, repo.indexed_at, includeIsolated]);

  useEffect(() => {
    if (!data || !container.current || data.nodes.length === 0) return;
    const text = cssVar("--text") || "#e6e6e6";
    const edgeColor = cssVar("--border-strong") || "#555";
    const accent = cssVar("--accent") || "#6d5efc";

    const nodes = new DataSet(
      data.nodes.map((n) => ({
        id: n.id,
        label: n.label,
        title: `${n.id}\n${n.imports} imports · used by ${n.imported_by}`,
        value: 1 + n.imported_by * 2 + n.imports,
        color: { background: languageColor(n.language), border: languageColor(n.language), highlight: { background: accent, border: accent } },
      })),
    );
    const edges = new DataSet(data.edges.map((e, i) => ({ id: i, from: e.source, to: e.target })));

    const net = new Network(
      container.current,
      { nodes, edges },
      {
        nodes: { shape: "dot", scaling: { min: 6, max: 30 }, font: { color: text, size: 12, face: "inherit" }, borderWidth: 1 },
        edges: {
          arrows: { to: { enabled: true, scaleFactor: 0.5 } },
          color: { color: edgeColor, highlight: accent, opacity: 0.8 },
          smooth: { enabled: true, type: "continuous", roundness: 0.3 },
          width: 1,
        },
        physics: {
          solver: "forceAtlas2Based",
          forceAtlas2Based: { gravitationalConstant: -60, springLength: 90, avoidOverlap: 0.4 },
          stabilization: { iterations: 250 },
        },
        interaction: { hover: true, tooltipDelay: 150 },
      },
    );
    net.on("selectNode", (params) => setSelected(params.nodes[0] as string));
    net.on("deselectNode", () => setSelected(null));
    net.on("doubleClick", (params) => params.nodes[0] && onOpenFile(params.nodes[0] as string));
    net.once("stabilizationIterationsDone", () => net.setOptions({ physics: { enabled: false } }));
    network.current = net;
    return () => {
      net.destroy();
      network.current = null;
    };
  }, [data, onOpenFile]);

  const focus = (path: string) => {
    setSelected(path);
    network.current?.selectNodes([path]);
    network.current?.focus(path, { scale: 1.2, animation: { duration: 400, easingFunction: "easeInOutQuad" } });
  };

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q || !data) return [];
    return data.nodes.filter((n) => n.id.toLowerCase().includes(q)).slice(0, 8);
  }, [query, data]);

  const legend = useMemo(() => {
    const counts = new Map<string, number>();
    data?.nodes.forEach((n) => n.language && counts.set(n.language, (counts.get(n.language) ?? 0) + 1));
    return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  }, [data]);

  const detail = useMemo(() => {
    if (!selected || !data) return null;
    return {
      imports: data.edges.filter((e) => e.source === selected).map((e) => e.target),
      importedBy: data.edges.filter((e) => e.target === selected).map((e) => e.source),
    };
  }, [selected, data]);

  return (
    <section className="graph">
      <div className="toolbar">
        <div className="search">
          <Search size={14} />
          <input
            placeholder="Find a file…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && matches[0] && (focus(matches[0].id), setQuery(""))}
            aria-label="Find a file in the graph"
          />
          {matches.length > 0 && (
            <ul className="search-results">
              {matches.map((m) => (
                <li key={m.id}>
                  <button onClick={() => (focus(m.id), setQuery(""))}>{m.id}</button>
                </li>
              ))}
            </ul>
          )}
        </div>
        <label className="checkbox">
          <input type="checkbox" checked={includeIsolated} onChange={(e) => setIncludeIsolated(e.target.checked)} />
          Show files without imports
        </label>
        <button className="icon-button" title="Fit to screen" aria-label="Fit graph to screen" onClick={() => network.current?.fit({ animation: true })}>
          <Maximize2 size={16} />
        </button>
        {data && (
          <span className="muted small toolbar-end">
            {data.nodes.length} of {data.total_files} files · {data.edges.length} links
          </span>
        )}
      </div>

      <div className="graph-body">
        {error && <p className="form-error pad">{error}</p>}
        {!data && !error && <p className="muted pad">Loading graph…</p>}
        {data && data.nodes.length === 0 && (
          <div className="empty pad">
            <p>No import relationships were detected between files in this repository.</p>
            <p className="muted small">Supported: Python, JavaScript/TypeScript, Go, Java/Kotlin, C/C++ and Rust.</p>
          </div>
        )}
        <div ref={container} className="graph-canvas" />

        {legend.length > 0 && (
          <ul className="graph-legend">
            {legend.map(([lang, count]) => (
              <li key={lang}>
                <span className="dot" style={{ background: languageColor(lang) }} />
                {languageLabel(lang)} <span className="muted">{count}</span>
              </li>
            ))}
          </ul>
        )}

        {selected && detail && (
          <aside className="graph-detail">
            <h3 className="mono">{selected}</h3>
            <button className="button small" onClick={() => onOpenFile(selected)}>
              View chunks
            </button>
            <EdgeList title="Imports" paths={detail.imports} onPick={focus} />
            <EdgeList title="Used by" paths={detail.importedBy} onPick={focus} />
          </aside>
        )}
      </div>
    </section>
  );
}

function EdgeList({ title, paths, onPick }: { title: string; paths: string[]; onPick: (p: string) => void }) {
  return (
    <div className="edge-list">
      <h4>
        {title} <span className="muted">{paths.length}</span>
      </h4>
      {paths.length === 0 ? (
        <p className="muted small">None</p>
      ) : (
        <ul>
          {paths.map((p) => (
            <li key={p}>
              <button className="link mono" onClick={() => onPick(p)}>
                {p}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
