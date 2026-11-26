import hljs from "highlight.js/lib/common";

const ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;" };

export function highlightCode(code: string, language?: string): string {
  try {
    if (language && hljs.getLanguage(language)) return hljs.highlight(code, { language, ignoreIllegals: true }).value;
  } catch {
    /* fall through to plain text */
  }
  return code.replace(/[&<>]/g, (c) => ESCAPES[c]);
}

/**
 * Highlight ``code`` and split the HTML into one string per source line. Spans that cross a
 * newline are closed at the end of the line and reopened on the next, so every line is valid HTML.
 */
export function highlightLines(code: string, language?: string): string[] {
  const html = highlightCode(code, language);
  const lines: string[] = [];
  const open: string[] = [];
  let current = "";
  const token = /(<span[^>]*>)|(<\/span>)|(\n)|([^<\n]+)/g;
  for (const [, openTag, closeTag, newline, text] of html.matchAll(token)) {
    if (openTag) {
      open.push(openTag);
      current += openTag;
    } else if (closeTag) {
      open.pop();
      current += closeTag;
    } else if (newline) {
      lines.push(current + "</span>".repeat(open.length));
      current = open.join("");
    } else if (text) {
      current += text;
    }
  }
  lines.push(current + "</span>".repeat(open.length));
  return lines;
}

/** Recognises citations like `src/app/main.py:12-40` or `main.py:7`. */
const CITATION_RE = /^([\w@~.+/-]+\.[\w]+):(\d+)(?:\s*[-–]\s*(\d+))?$/;

export interface Citation {
  path: string;
  start: number;
  end: number;
}

export function parseCitation(text: string): Citation | null {
  const match = CITATION_RE.exec(text.trim());
  if (!match) return null;
  const start = Number(match[2]);
  const end = match[3] ? Number(match[3]) : start;
  return { path: match[1], start: Math.min(start, end), end: Math.max(start, end) };
}

/** A bare file path such as `src/app/main.py`, with no line numbers. */
const PATH_RE = /^[\w@~.+-]+(?:\/[\w@~.+-]+)*\.\w+$/;

/**
 * Turn a bare file path into a citation when it names one of the answer's sources. Smaller models
 * often cite `src/app/main.py` instead of `src/app/main.py:12-40`; this points the link at the
 * first excerpt of that file the answer was given.
 */
export function citationForPath(text: string, sources: { path: string; start_line: number; end_line: number }[]): Citation | null {
  const path = text.trim();
  if (!PATH_RE.test(path)) return null;
  const source =
    sources.find((s) => s.path === path) ??
    sources.find((s) => s.path.endsWith("/" + path)) ??
    (path.includes("/") ? sources.find((s) => path.endsWith("/" + s.path)) : undefined);
  return source ? { path: source.path, start: source.start_line, end: source.end_line } : null;
}
