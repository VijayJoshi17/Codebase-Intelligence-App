import { readNdjson } from "./ndjson";
import type { ChatEvent, ChatMode, Chunk, GraphData, GuideEvent, Health, ImpactEvent, ImpactRequest, LineHistory, Repo, RepoFile, Tour, UpdateCheck } from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function errorFrom(response: Response): Promise<ApiError> {
  let message = `${response.status} ${response.statusText}`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* not JSON */
  }
  return new ApiError(message, response.status);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(BASE + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) throw await errorFrom(response);
  return (response.status === 204 ? undefined : await response.json()) as T;
}

const enc = encodeURIComponent;

export const api = {
  health: () => request<Health>("/api/health"),
  listRepos: () => request<Repo[]>("/api/repos"),
  getRepo: (id: string) => request<Repo>(`/api/repos/${enc(id)}`),
  indexRepo: (url: string, force = false) =>
    request<Repo>("/api/repos", { method: "POST", body: JSON.stringify({ url, force }) }),
  deleteRepo: (id: string) => request<void>(`/api/repos/${enc(id)}`, { method: "DELETE" }),
  setAutoUpdate: (id: string, autoUpdate: boolean) =>
    request<Repo>(`/api/repos/${enc(id)}`, { method: "PATCH", body: JSON.stringify({ auto_update: autoUpdate }) }),
  checkForUpdates: (id: string) => request<UpdateCheck>(`/api/repos/${enc(id)}/check`, { method: "POST" }),
  files: (id: string) => request<RepoFile[]>(`/api/repos/${enc(id)}/files`),
  chunks: (id: string, path: string) => request<Chunk[]>(`/api/repos/${enc(id)}/chunks?path=${enc(path)}`),
  tour: (id: string) => request<Tour>(`/api/repos/${enc(id)}/tour`),
  history: (id: string, path: string, start: number, end: number) =>
    request<LineHistory>(`/api/repos/${enc(id)}/history?path=${enc(path)}&start=${start}&end=${end}`),
  graph: (id: string, includeIsolated = false) =>
    request<GraphData>(`/api/repos/${enc(id)}/graph?include_isolated=${includeIsolated}`),

  async *chat(
    id: string,
    question: string,
    history: { role: "user" | "assistant"; content: string }[],
    signal?: AbortSignal,
    mode: ChatMode = "fast",
  ): AsyncGenerator<ChatEvent> {
    const response = await fetch(`${BASE}/api/repos/${enc(id)}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, mode }),
      signal,
    });
    if (!response.ok || !response.body) throw await errorFrom(response);
    yield* readNdjson<ChatEvent>(response.body);
  },

  /** The written onboarding guide (generated once per indexed commit; `refresh` writes a new one). */
  async *guide(id: string, refresh = false, signal?: AbortSignal): AsyncGenerator<GuideEvent> {
    const response = await fetch(`${BASE}/api/repos/${enc(id)}/tour/guide`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh }),
      signal,
    });
    if (!response.ok || !response.body) throw await errorFrom(response);
    yield* readNdjson<GuideEvent>(response.body);
  },

  /** What a diff or pull request affects: one `impact` event, then (with `explain`) the review as tokens. */
  async *impact(id: string, body: ImpactRequest, signal?: AbortSignal): AsyncGenerator<ImpactEvent> {
    const response = await fetch(`${BASE}/api/repos/${enc(id)}/impact`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok || !response.body) throw await errorFrom(response);
    yield* readNdjson<ImpactEvent>(response.body);
  },
};
