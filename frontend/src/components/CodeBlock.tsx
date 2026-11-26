import { Check, Copy } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { highlightLines } from "../lib/highlight";

interface Props {
  code: string;
  language?: string;
  /** Number of the first line. Omit to hide the line-number gutter. */
  startLine?: number;
  /** Inclusive line range (in file line numbers) to mark as cited. */
  highlight?: { start: number; end: number };
  maxHeight?: number;
}

/** A code listing: syntax highlighting, line numbers, cited lines marked, copy button. */
export function CodeBlock({ code, language, startLine, highlight, maxHeight }: Props) {
  const lines = useMemo(() => highlightLines(code, language), [code, language]);
  const [copied, setCopied] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);
  const first = startLine ?? 1;

  // Bring the first cited line into view inside the listing (not the page).
  useEffect(() => {
    const box = scroller.current;
    const target = box?.querySelector<HTMLElement>(".ln.cited");
    if (box && target) box.scrollTop = Math.max(0, target.offsetTop - 24);
  }, [highlight?.start, highlight?.end, code]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      /* clipboard unavailable */
    }
  };

  return (
    <div className="code">
      <button className="code-copy" onClick={copy} title="Copy" aria-label="Copy code">
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
      <div className="code-scroll" ref={scroller} style={maxHeight ? { maxHeight } : undefined}>
        <pre className={startLine === undefined ? "no-gutter" : undefined}>
          {lines.map((html, i) => {
            const n = first + i;
            const cited = highlight && n >= highlight.start && n <= highlight.end;
            return (
              <div key={i} className={`ln${cited ? " cited" : ""}`}>
                {startLine !== undefined && <span className="ln-no">{n}</span>}
                <code className="hljs" dangerouslySetInnerHTML={{ __html: html || " " }} />
              </div>
            );
          })}
        </pre>
      </div>
    </div>
  );
}
