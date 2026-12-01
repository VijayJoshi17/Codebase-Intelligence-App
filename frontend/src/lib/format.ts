// Shared display helpers.

const LANGUAGE_LABELS: Record<string, string> = {
  javascript: "JavaScript",
  typescript: "TypeScript",
  csharp: "C#",
  cpp: "C++",
  xml: "HTML",
  plaintext: "Text",
  rst: "reStructuredText",
  ini: "TOML",
  yaml: "YAML",
  json: "JSON",
  css: "CSS",
  scss: "SCSS",
  sql: "SQL",
};

export function languageLabel(language: string): string {
  return LANGUAGE_LABELS[language] ?? language.charAt(0).toUpperCase() + language.slice(1);
}

/** Compact age: "now", "12m", "3h", "2d". */
export function relativeTime(iso: string | null): string {
  if (!iso) return "";
  const seconds = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return "now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h`;
  return `${Math.round(hours / 24)}d`;
}

export function formatNumber(n: number): string {
  return new Intl.NumberFormat("en").format(n);
}

export const STATUS_LABELS: Record<string, string> = {
  queued: "Queued",
  cloning: "Cloning",
  scanning: "Reading files",
  embedding: "Embedding",
  graphing: "Mapping modules",
  ready: "Ready",
  failed: "Failed",
};

/** Colors for graph groups (top-level folders). Muted so the selection can carry the accent. */
export const GROUP_COLORS = ["#7f9fbf", "#8cb59a", "#c4a473", "#a993b8", "#72aeab", "#c48d7d", "#9aa3ad"];

export function uid(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

/** localStorage that never throws (private mode, blocked storage, quota). */
export const safeStorage = {
  get<T>(key: string, fallback: T): T {
    try {
      const raw = window.localStorage.getItem(key);
      return raw ? (JSON.parse(raw) as T) : fallback;
    } catch {
      return fallback;
    }
  },
  set(key: string, value: unknown): void {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* ignore */
    }
  },
  remove(key: string): void {
    try {
      window.localStorage.removeItem(key);
    } catch {
      /* ignore */
    }
  },
};

/** A commit's date, e.g. "8 Nov 2024". */
export function commitDate(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso.slice(0, 10) : date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}
