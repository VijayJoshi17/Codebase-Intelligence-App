import { Maximize2, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { DataSet, Network } from "vis-network/standalone";
import { api } from "../lib/api";
import { GROUP_COLORS } from "../lib/format";
import { useResolvedTheme } from "../lib/theme";
import type { GraphData, Module, Repo } from "../lib/types";

interface Props {
  repo: Repo;
  onOpenFile: (path: string) => void;
}

const CONTAINERS = new Set(["src", "lib", "packages", "pkg", "internal", "cmd", "apps", "app"]);

/** The folder a file belongs to for coloring: `src/foo/bar.py` -> `src/foo`, `tests/x.py` -> `tests`. */
function groupOf(path: string): string {
  const dirs = path.split("/").slice(0, -1);
  if (!dirs.length) return "/";
  return CONTAINERS.has(dirs[0]) && dirs.length > 1 ? `${dirs[0]}/${dirs[1]}` : dirs[0];
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Interactive map of which files import which. */
export function GraphPanel({ repo, onOpenFile }: Props) {
  const [data, setData] = useState<GraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [includeIsolated, setIncludeIsolated] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [colorBy, setColorBy] = useState<"module" | "folder">("module");
  const [activeModule, setActiveModule] = useState<number | null>(null);
  const container = useRef<HTMLDivElement>(null);
  const network = useRef<Network | null>(null);
  const theme = useResolvedTheme();

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setError(null);
    setSelected(null);
    setActiveModule(null);
    api
      .graph(repo.id, includeIsolated)
      .then((graph) => !cancelled && setData(graph))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [repo.id, repo.indexed_at, includeIsolated]);

  const byModule = colorBy === "module" && !!data?.modules.length;
  const keyOf = useMemo(
    () => (n: { id: string; module: number | null }) => (byModule ? `m${n.module ?? -1}` : groupOf(n.id)),
    [byModule],
  );
  const moduleTitles = useMemo(() => new Map((data?.modules ?? []).map((m) => [`m${m.id}`, m.title])), [data]);

  const groups = useMemo(() => {
    const counts = new Map<string, number>();
    data?.nodes.forEach((n) => counts.set(keyOf(n), (counts.get(keyOf(n)) ?? 0) + 1));
    const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1]);
    const color = new Map(ordered.map(([g], i) => [g, GROUP_COLORS[i % GROUP_COLORS.length]]));
    return { ordered, color };
  }, [data, keyOf]);

  useEffect(() => {
    if (!data || !container.current || data.nodes.length === 0) return;
    const text = cssVar("--text-2") || "#a1a1a6";
    const edge = cssVar("--graph-edge") || "rgba(237,237,237,0.16)";
    const accent = cssVar("--accent") || "#e5a43b";
    const font = cssVar("--font-sans") || "sans-serif";

    const nodes = new DataSet(
      data.nodes.map((n) => {
        const fill = groups.color.get(keyOf(n)) ?? GROUP_COLORS[0];
        return {
          id: n.id,
          label: n.label,
          title: `${n.id}\n${n.imports} imports · used by ${n.imported_by}`,
          value: 1 + n.imported_by * 2 + n.imports,
          color: { background: fill, border: fill, highlight: { background: accent, border: accent }, hover: { background: fill, border: text } },
        };
      }),
    );
    const edges = new DataSet(data.edges.map((e, i) => ({ id: i, from: e.source, to: e.target })));

    const net = new Network(
      container.current,
      { nodes, edges },
      {
        nodes: { shape: "dot", scaling: { min: 5, max: 26 }, font: { color: text, size: 12, face: font }, borderWidth: 0 },
        edges: {
          arrows: { to: { enabled: true, scaleFactor: 0.4 } },
          color: { color: edge, highlight: accent, hover: text, inherit: false },
          smooth: { enabled: true, type: "continuous", roundness: 0.25 },
          width: 1,
          selectionWidth: 0.5,
        },
        physics: {
          solver: "forceAtlas2Based",
          forceAtlas2Based: { gravitationalConstant: -70, springLength: 100, avoidOverlap: 0.5 },
          stabilization: { iterations: 300 },
        },
        interaction: { hover: true, tooltipDelay: 200 },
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
    // `theme` is a dependency so the canvas redraws with the new theme's colors.
  }, [data, groups, keyOf, onOpenFile, theme]);

  const focus = (path: string) => {
    setActiveModule(null);
    setSelected(path);
    setQuery("");
    network.current?.selectNodes([path]);
    network.current?.focus(path, { scale: 1.2, animation: { duration: 400, easingFunction: "easeOutQuad" } });
  };

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q || !data) return [];
    return data.nodes.filter((n) => n.id.toLowerCase().includes(q)).slice(0, 8);
  }, [query, data]);

  const showModule = (module: Module) => {
    const ids = (data?.nodes ?? []).filter((n) => n.module === module.id).map((n) => n.id);
    setActiveModule(module.id);
    setSelected(null);
    network.current?.selectNodes(ids);
    if (ids.length) network.current?.fit({ nodes: ids, animation: { duration: 400, easingFunction: "easeOutQuad" } });
  };

  const selectedModule = useMemo(() => {
    const node = data?.nodes.find((n) => n.id === selected);
    return node && node.module !== null ? data?.modules.find((m) => m.id === node.module) : undefined;
  }, [data, selected]);

  const detail = useMemo(() => {
    if (!selected || !data) return null;
    return {
      imports: data.edges.filter((e) => e.source === selected).map((e) => e.target),
      usedBy: data.edges.filter((e) => e.target === selected).map((e) => e.source),
    };
  }, [selected, data]);

  return (
    <section className="graph">
      <div className="toolbar">
        <div className="search">
          <Search size={16} />
          <input
            placeholder="Find file"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && matches[0] && focus(matches[0].id)}
            aria-label="Find a file in the graph"
          />
          {matches.length > 0 && (
            <ul className="menu">
              {matches.map((m) => (
                <li key={m.id}>
                  <button className="mono" onClick={() => focus(m.id)}>
                    {m.id}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
        {!!data?.modules.length && (
          <div className="segmented small" role="radiogroup" aria-label="Color nodes by">
            {(["module", "folder"] as const).map((mode) => (
              <button key={mode} role="radio" aria-checked={colorBy === mode} className={colorBy === mode ? "active" : ""} onClick={() => setColorBy(mode)}>
                {mode === "module" ? "Modules" : "Folders"}
              </button>
            ))}
          </div>
        )}
        <label className="checkbox">
          <input type="checkbox" checked={includeIsolated} onChange={(e) => setIncludeIsolated(e.target.checked)} />
          Files without imports
        </label>
        <button className="icon-button" title="Fit to view" aria-label="Fit graph to view" onClick={() => network.current?.fit({ animation: { duration: 300, easingFunction: "easeOutQuad" } })}>
          <Maximize2 size={16} />
        </button>
        {data && (
          <span className="toolbar-meta mono muted">
            {data.nodes.length} of {data.total_files} files · {data.edges.length} links
          </span>
        )}
      </div>

      <div className="graph-body">
        {error && <p className="field-error inset">{error}</p>}
        {!data && !error && <p className="muted inset">Loading graph</p>}
        {data && data.nodes.length === 0 && (
          <div className="inset empty-note">
            <p>No imports between files were found in this repository.</p>
            <p className="muted small">Imports are read from Python, JavaScript, TypeScript, Go, Java, Kotlin, C, C++ and Rust.</p>
          </div>
        )}
        <div ref={container} className="graph-canvas" />

        {groups.ordered.length > 1 && (
          <ul className="graph-legend">
            {groups.ordered.slice(0, 7).map(([group, count]) => (
              <li key={group}>
                <span className="swatch" style={{ background: groups.color.get(group) }} />
                <span className={byModule ? "legend-name" : "mono"}>{byModule ? (moduleTitles.get(group) ?? "Other") : group}</span>
                <span className="mono muted">{count}</span>
              </li>
            ))}
          </ul>
        )}

        {!selected && !!data?.modules.length && (
          <aside className="graph-detail">
            <p className="graph-detail-heading">
              Modules <span className="mono muted">{data.modules.length}</span>
            </p>
            <p className="muted small">Communities found in the code graph by how files import and call each other.</p>
            <ul className="module-list">
              {data.modules.map((m) => (
                <li key={m.id}>
                  <button className={`module-item${activeModule === m.id ? " active" : ""}`} onClick={() => showModule(m)}>
                    <span className="module-item-title">
                      {byModule && <span className="swatch" style={{ background: groups.color.get(`m${m.id}`) ?? "var(--hairline-strong)" }} />}
                      {m.title}
                      <span className="mono muted">{m.files.length}</span>
                    </span>
                    <span className="module-summary">{m.summary}</span>
                    {m.key_symbols.length > 0 && <span className="mono muted module-symbols">{m.key_symbols.slice(0, 4).join(" · ")}</span>}
                  </button>
                </li>
              ))}
            </ul>
          </aside>
        )}

        {selected && detail && (
          <aside className="graph-detail">
            <p className="graph-detail-path mono">{selected}</p>
            {selectedModule && (
              <p className="small">
                <span className="muted">Module</span> {selectedModule.title}
              </p>
            )}
            <button className="button secondary small" onClick={() => onOpenFile(selected)}>
              Open file
            </button>
            <EdgeList title="Imports" paths={detail.imports} onPick={focus} />
            <EdgeList title="Used by" paths={detail.usedBy} onPick={focus} />
          </aside>
        )}
      </div>
    </section>
  );
}

function EdgeList({ title, paths, onPick }: { title: string; paths: string[]; onPick: (p: string) => void }) {
  return (
    <div className="edge-list">
      <p className="edge-list-title">
        {title} <span className="mono muted">{paths.length}</span>
      </p>
      {paths.length === 0 ? (
        <p className="muted small">None</p>
      ) : (
        <ul>
          {paths.map((p) => (
            <li key={p}>
              <button className="edge-link mono" onClick={() => onPick(p)}>
                {p}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
