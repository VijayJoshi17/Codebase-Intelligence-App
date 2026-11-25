import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeBlock } from "./CodeBlock";

/** Renders assistant answers: GitHub-flavoured Markdown with highlighted code fences. */
export function Markdown({ text }: { text: string }) {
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
            if (!match && !value.includes("\n")) return <code className="inline-code">{children}</code>;
            return <CodeBlock code={value} language={match?.[1]} />;
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
