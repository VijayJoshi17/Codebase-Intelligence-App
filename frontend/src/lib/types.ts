export type RepoStatus = "queued" | "cloning" | "scanning" | "embedding" | "ready" | "failed";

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
  languages: Record<string, number>;
  embedding_model: string | null;
  needs_reindex: boolean;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
}

export interface Health {
  status: "ok";
  provider: "gemini" | "ollama" | string;
  llm_configured: boolean;
  llm_message: string | null;
  generation_model: string;
  embedding_model: string;
}

export type MatchType = "semantic" | "keyword" | "hybrid" | "related";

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
  snippet: string;
  url: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  error?: string;
  pending?: boolean;
}

export type ChatEvent =
  | { type: "sources"; sources: Source[] }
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
}

export interface GraphData {
  nodes: GraphNode[];
  edges: { source: string; target: string }[];
  total_files: number;
}

export const BUSY_STATUSES: RepoStatus[] = ["queued", "cloning", "scanning", "embedding"];
