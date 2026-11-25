// Shared display helpers.

const LANGUAGE_COLORS: Record<string, string> = {
  python: "#3572A5",
  javascript: "#E0B420",
  typescript: "#3178C6",
  java: "#B07219",
  kotlin: "#A97BFF",
  go: "#00ADD8",
  rust: "#DEA584",
  c: "#7A7A7A",
  cpp: "#F34B7D",
  csharp: "#178600",
  ruby: "#CC342D",
  php: "#4F5D95",
  swift: "#F05138",
  scala: "#DC322F",
  markdown: "#4A9C8C",
  rst: "#6E8FA8",
  json: "#8C8C3A",
  yaml: "#CB171E",
  xml: "#E34C26",
  css: "#663399",
  scss: "#C6538C",
  bash: "#4EAA25",
  sql: "#E38C00",
  dockerfile: "#384D54",
};

export function languageColor(language: string | null | undefined): string {
  return (language && LANGUAGE_COLORS[language]) || "#8A8F98";
}

const LANGUAGE_LABELS: Record<string, string> = {
  javascript: "JavaScript",
  typescript: "TypeScript",
  csharp: "C#",
  cpp: "C++",
  xml: "HTML",
  plaintext: "Text",
  rst: "reStructuredText",
  ini: "TOML/INI",
};

export function languageLabel(language: string): string {
  return LANGUAGE_LABELS[language] ?? language.charAt(0).toUpperCase() + language.slice(1);
}

export function relativeTime(iso: string | null): string {
  if (!iso) return "";
  const seconds = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.round(hours / 24)}d ago`;
}

export function compactNumber(n: number): string {
  return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n);
}

export const STATUS_LABELS: Record<string, string> = {
  queued: "Queued",
  cloning: "Cloning",
  scanning: "Scanning files",
  embedding: "Embedding",
  ready: "Ready",
  failed: "Failed",
};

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
