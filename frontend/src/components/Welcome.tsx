import { type FormEvent, useState } from "react";
import { CodeBlock } from "./CodeBlock";
import { CitationLink } from "./Markdown";
import { toRepoUrl } from "./Sidebar";

const EXAMPLES = ["pallets/itsdangerous", "pallets/click", "fastapi/typer"];

// A real excerpt from pallets/itsdangerous (src/itsdangerous/signer.py), used as the preview.
const PREVIEW_CODE = `    @property
    def secret_key(self) -> bytes:
        """The newest (last) entry in the :attr:\`secret_keys\` list. This
        is for compatibility from before key rotation support was added.
        """
        return self.secret_keys[-1]`;

interface Props {
  onIndex: (url: string, force: boolean) => Promise<void>;
  disabled: boolean;
}

/** First run: what the product does, the one action, and a preview of a real cited answer. */
export function Welcome({ onIndex, disabled }: Props) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const start = async (input: string) => {
    const value = toRepoUrl(input);
    if (!value) {
      setError(input.trim() ? "Use owner/repo or a github.com URL" : "Enter a repository, like pallets/flask");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onIndex(value, false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void start(url.trim());
  };

  return (
    <div className="welcome">
      <div className="welcome-text">
        <h1>Ask questions about a GitHub repository</h1>
        <p className="welcome-sub">
          The repository is cloned, split into functions and classes, and indexed on this machine. Every answer cites the files and lines it comes from.
        </p>
        <form className="welcome-form" onSubmit={submit}>
          <input
            type="text"
            inputMode="url"
            autoComplete="off"
            spellCheck={false}
            placeholder="owner/repo or github.com URL"
            value={url}
            onChange={(e) => {
              setUrl(e.target.value);
              setError(null);
            }}
            disabled={disabled}
            aria-label="GitHub repository URL"
          />
          <button className="button primary large" type="submit" disabled={disabled || busy}>
            Index repository
          </button>
        </form>
        {error && <p className="field-error">{error}</p>}
        <p className="welcome-examples">
          <span className="muted">Try</span>
          {EXAMPLES.map((name) => (
            <button key={name} className="text-link mono" disabled={disabled || busy} onClick={() => void start(name)}>
              {name}
            </button>
          ))}
        </p>
      </div>

      <figure className="preview" aria-label="Example answer">
        <div className="preview-window">
          <div className="preview-bar mono muted">pallets / itsdangerous</div>
          <div className="preview-body">
            <p className="question">What is Signer.secret_key?</p>
            <div className="markdown">
              <p>
                A read-only property that returns the newest key, the last entry in <code className="inline-code">secret_keys</code>. It is kept for code
                written before key rotation was supported. <CitationLink citation={{ path: "src/itsdangerous/signer.py", start: 175, end: 180 }} onClick={() => undefined} active />
              </p>
            </div>
            <CodeBlock code={PREVIEW_CODE} language="python" startLine={175} highlight={{ start: 176, end: 180 }} />
          </div>
        </div>
      </figure>
    </div>
  );
}
