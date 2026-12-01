export type RepoStatus = "queued" | "cloning" | "scanning" | "embedding" | "graphing" | "ready" | "failed";

export interface Repo {
  id: string;
  owner: string;
  name: string;
  full_name: string;
  url: string;
  status: RepoStatus;
  message: string | null;
  progress_done: number;
  progress_total: number;
  commit: string | null;
  branch: string | null;
  file_count: number;
  chunk_count: number;
  edge_count: number;
  symbol_count: number;
  call_count: number;
  community_count: number;
  languages: Record<string, number>;
  embedding_model: string | null;
  /** From the last (re-)index: chunks and module summaries kept because their content didn't change. */
  embeddings_reused: number;
  summaries_reused: number;
  needs_reindex: boolean;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
  /** Re-index automatically when the branch gets new commits. */
  auto_update: boolean;
  last_checked_at: string | null;
  /** Being re-indexed while the current index keeps answering. */
  updating: boolean;
}

export interface UpdateCheck {
  repo_id: string;
  remote_commit: string | null;
  updating: boolean;
  reason: "updated" | "up-to-date" | "busy" | "unreachable" | "off";
}

export interface Health {
  status: "ok";
  provider: "gemini" | "ollama" | "openai" | string;
  llm_configured: boolean;
  llm_message: string | null;
  generation_model: string;
  embedding_model: string;
}

export type MatchType = "semantic" | "keyword" | "hybrid" | "graph" | "related" | "agent";

export type ChatMode = "fast" | "deep";

/** One tool call made by the agent in Deep mode. */
export interface AgentStep {
  index: number;
  tool: string;
  title: string;
  detail: string;
  location: { path: string; start: number; end: number } | null;
  error: boolean;
}

export interface Source {
  id: string;
  path: string;
  language: string;
  start_line: number;
  end_line: number;
  kind: string;
  symbol: string | null;
  match: MatchType;
  similarity: number | null;
  note: string | null;
  snippet: string;
  url: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  modules?: Module[];
  steps?: AgentStep[];
  mode?: ChatMode;
  error?: string;
  pending?: boolean;
  /** A follow-up rewritten to stand alone ("that" resolved from the conversation), as it was searched. */
  rewrite?: string;
  /** Code terms the model guessed and searched along with the question (query expansion). */
  expansion?: string;
}

export type ChatEvent =
  | { type: "rewrite"; question: string }
  | { type: "sources"; sources: Source[]; modules?: Module[]; expansion?: string }
  | { type: "step"; step: AgentStep }
  | { type: "token"; text: string }
  | { type: "done" }
  | { type: "error"; message: string };

export interface RepoFile {
  path: string;
  language: string;
  chunk_count: number;
}

export interface Chunk {
  id: string;
  path: string;
  language: string;
  start_line: number;
  end_line: number;
  kind: string;
  symbol: string | null;
  text: string;
}

export interface GraphNode {
  id: string;
  label: string;
  language: string | null;
  directory: string;
  imports: number;
  imported_by: number;
  module: number | null;
}

/** A community of the code knowledge graph (GraphRAG), with its summary. */
export interface Module {
  id: number;
  title: string;
  summary: string;
  files: string[];
  key_symbols: string[];
  generated: boolean;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: { source: string; target: string }[];
  total_files: number;
  modules: Module[];
}

export const BUSY_STATUSES: RepoStatus[] = ["queued", "cloning", "scanning", "embedding", "graphing"];

// ---------- Change impact ----------
export interface ImpactSymbol {
  qualname: string;
  kind: string;
  path: string;
  start: number;
  end: number;
  signature: string;
}

export interface ImpactReport {
  files: {
    path: string;
    old_path: string | null;
    status: "modified" | "added" | "deleted" | "renamed";
    added: number;
    removed: number;
    indexed: boolean;
    module: string | null;
    symbols: string[];
  }[];
  changed: (ImpactSymbol & { lines_changed: number; callers: number; removed: boolean })[];
  impacted: (ImpactSymbol & { depth: number; via: string; test: boolean })[];
  dependent_files: string[];
  tests: string[];
  modules: string[];
  risk: "low" | "medium" | "high";
  risk_reasons: string[];
  truncated: boolean;
  pull_request: { number: number; title: string; url: string; base_sha: string | null; head_sha: string | null } | null;
  stale_index: boolean;
}

export type ImpactEvent =
  | { type: "impact"; report: ImpactReport }
  | { type: "token"; text: string }
  | { type: "error"; message: string }
  | { type: "done" };

export interface ImpactRequest {
  diff?: string;
  pr_url?: string;
  max_depth?: number;
  explain?: boolean;
}

// ---------- Guided tour ----------
export interface TourSymbol {
  qualname: string;
  kind: string;
  path: string;
  start: number;
  end: number;
  signature: string;
}

export interface TourStop {
  path: string;
  reason: string;
  module: number | null;
  entry: boolean;
  imported_by: number;
  imports: number;
  symbols: TourSymbol[];
}

export interface TourModule {
  id: number;
  title: string;
  summary: string;
  generated: boolean;
  files: string[];
  key_symbols: TourSymbol[];
  depends_on: { id: number; weight: number }[];
  used_by: { id: number; weight: number }[];
  layer: number;
  secondary: boolean;
  tests: string[];
  lines: number;
}

export interface Tour {
  stops: TourStop[];
  modules: TourModule[];
  edges: { source: number; target: number; weight: number }[];
  guide: string | null;
}

export type GuideEvent = { type: "token"; text: string } | { type: "error"; message: string } | { type: "done" };

// ---------- Git history ----------
export interface HistoryCommit {
  sha: string;
  author: string;
  date: string;
  subject: string;
  body: string;
  url: string;
  lines?: number;
}

export interface LineHistory {
  available: boolean;
  window: number;
  complete?: boolean;
  lines: HistoryCommit[];
  older_lines: number;
  recent: HistoryCommit[];
}
