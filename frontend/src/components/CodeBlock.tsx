import hljs from "highlight.js/lib/common";
import { Check, Copy } from "lucide-react";
import { useMemo, useState } from "react";

function highlight(code: string, language?: string): string {
  try {
    if (language && hljs.getLanguage(language)) return hljs.highlight(code, { language }).value;
  } catch {
    /* fall through */
  }
  return code.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]!);
}

interface Props {
  code: string;
  language?: string;
  startLine?: number;
  maxHeight?: number;
}

/** Syntax-highlighted code with optional line numbers and a copy button. */
export function CodeBlock({ code, language, startLine, maxHeight }: Props) {
  const html = useMemo(() => highlight(code, language), [code, language]);
  const [copied, setCopied] = useState(false);
  const lineCount = code.split("\n").length;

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
    <div className="code-block" style={maxHeight ? { maxHeight } : undefined}>
      <button className="code-copy" onClick={copy} title="Copy code" aria-label="Copy code">
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
      <pre>
        {startLine !== undefined && (
          <span className="code-gutter" aria-hidden>
            {Array.from({ length: lineCount }, (_, i) => startLine + i).join("\n")}
          </span>
        )}
        <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
      </pre>
    </div>
  );
}
