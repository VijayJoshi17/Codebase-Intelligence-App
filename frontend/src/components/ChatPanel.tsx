import { AlertCircle, Eraser, SendHorizontal, Square } from "lucide-react";
import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { useChat } from "../hooks/useChat";
import type { Repo } from "../lib/types";
import { Markdown } from "./Markdown";
import { SourceList } from "./SourceList";

const EXAMPLES = [
  "What does this project do, and how is it structured?",
  "Where is the main entry point?",
  "How is configuration loaded?",
  "Which files handle data storage or database access?",
  "How are errors handled?",
  "What are the most important modules to read first?",
];

export function ChatPanel({ repo }: { repo: Repo }) {
  const { messages, busy, send, stop, clear } = useChat(repo.id);
  const [draft, setDraft] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = scroller.current;
    if (el && messages.length) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    input.current?.focus();
  }, [repo.id]);

  const submit = (text = draft) => {
    if (!text.trim() || busy) return;
    void send(text);
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <section className="chat">
      <div className="chat-scroll" ref={scroller}>
        {messages.length === 0 ? (
          <div className="chat-empty">
            <h2>Ask anything about {repo.name}</h2>
            <p className="muted">Answers are grounded in the indexed code and cite the files and lines they used.</p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} className="example" onClick={() => submit(example)}>
                  {example}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <ol className="messages">
            {messages.map((m) => (
              <li key={m.id} className={`message message-${m.role}`}>
                {m.role === "user" ? (
                  <div className="bubble">{m.content}</div>
                ) : (
                  <div className="answer">
                    {m.sources && <SourceList sources={m.sources} />}
                    {m.content ? <Markdown text={m.content} /> : m.pending && <TypingDots />}
                    {m.error && (
                      <p className="message-error">
                        <AlertCircle size={14} /> {m.error}
                      </p>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ol>
        )}
      </div>

      <div className="composer">
        <textarea
          ref={input}
          rows={1}
          value={draft}
          placeholder={`Ask about ${repo.name}…`}
          title="Enter to send, Shift+Enter for a new line"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          aria-label="Your question"
        />
        <div className="composer-actions">
          {messages.length > 0 && (
            <button className="icon-button" onClick={clear} title="Clear conversation" aria-label="Clear conversation">
              <Eraser size={16} />
            </button>
          )}
          {busy ? (
            <button className="button" onClick={stop} aria-label="Stop generating">
              <Square size={14} /> Stop
            </button>
          ) : (
            <button className="button primary" onClick={() => submit()} disabled={!draft.trim()} aria-label="Send">
              <SendHorizontal size={16} />
            </button>
          )}
        </div>
      </div>
    </section>
  );
}

function TypingDots() {
  return (
    <span className="typing" aria-label="Thinking">
      <span />
      <span />
      <span />
    </span>
  );
}
