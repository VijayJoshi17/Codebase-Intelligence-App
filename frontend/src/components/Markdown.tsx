import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { type Citation, citationForPath, parseCitation } from "../lib/highlight";
import type { Source } from "../lib/types";
import { CodeBlock } from "./CodeBlock";

interface Props {
  text: string;
  onCite?: (citation: Citation) => void;
  /** The answer's sources, so a bare `path/to/file.py` can link to the excerpt it came from. */
  sources?: Source[];
}

/**
 * Renders answers as GitHub-flavoured Markdown. Inline `path:12-40` citations become links into the
 * code, and so do bare `path` mentions of a file among the answer's sources.
 */
export function Markdown({ text, onCite, sources }: Props) {
  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ children, href }) => (
            <a href={href} target="_blank" rel="noreferrer noopener">
              {children}
            </a>
          ),
          pre: ({ children }) => <>{children}</>,
          code: ({ className, children }) => {
            const match = /language-([\w+-]+)/.exec(className ?? "");
            const value = String(children ?? "").replace(/\n$/, "");
            if (match || value.includes("\n")) return <CodeBlock code={value} language={match?.[1]} />;
            const citation = onCite ? (parseCitation(value) ?? citationForPath(value, sources ?? [])) : null;
            if (citation) return <CitationLink citation={citation} onClick={() => onCite!(citation)} />;
            return <code className="inline-code">{children}</code>;
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}

export function CitationLink({ citation, onClick, active }: { citation: Citation; onClick: () => void; active?: boolean }) {
  const range = citation.start === citation.end ? `${citation.start}` : `${citation.start}–${citation.end}`;
  return (
    <button className={`cite${active ? " active" : ""}`} onClick={onClick} title="Show these lines">
      {citation.path}
      <span className="cite-lines">:{range}</span>
    </button>
  );
}
