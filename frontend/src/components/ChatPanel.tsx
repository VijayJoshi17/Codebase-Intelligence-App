import { AlertCircle, ArrowUp, CornerDownLeft, Eraser, MessageSquare, Square } from "lucide-react";
import { type KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { useChat } from "../hooks/useChat";
import { api } from "../lib/api";
import { safeStorage } from "../lib/format";
import type { Citation } from "../lib/highlight";
import type { ChatMessage, ChatMode, Repo } from "../lib/types";
import { AgentTrace } from "./AgentTrace";
import { Markdown } from "./Markdown";
import { SourceList } from "./SourceList";
import { SourcePeek } from "./SourcePeek";

const GENERAL_QUESTIONS = [
  "What does this project do, and how is it organised?",
  "Where does execution start?",
  "How are errors handled?",
  "Which modules should I read first?",
];

/** Suggestions that mention this repo's most imported file, so they could only belong here. */
function useSuggestions(repo: Repo): string[] {
  const [hub, setHub] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setHub(null);
    api
      .graph(repo.id)
      .then((g) => {
        const top = [...g.nodes].sort((a, b) => b.imported_by - a.imported_by)[0];
        if (!cancelled && top && top.imported_by > 0) setHub(top.id);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [repo.id]);
  return hub ? [`What does ${hub} do, and which files depend on it?`, ...GENERAL_QUESTIONS.slice(0, 3)] : GENERAL_QUESTIONS;
}

interface Peek {
  citation: Citation;
  message: ChatMessage;
}

export function ChatPanel({ repo }: { repo: Repo }) {
  const { messages, busy, send, stop, clear } = useChat(repo.id);
  const [draft, setDraft] = useState("");
  const [peek, setPeek] = useState<Peek | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const suggestions = useSuggestions(repo);
  const [mode, setModeState] = useState<ChatMode>(() => safeStorage.get<ChatMode>("codeintel.mode", "fast"));
  const setMode = (next: ChatMode) => {
    setModeState(next);
    safeStorage.set("codeintel.mode", next);
  };

  // Follow a streaming answer only while the reader is at the bottom; scrolling up to read stops it.
  const following = useRef(true);
  const onScroll = () => {
    const el = scroller.current;
    if (el) following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const lastQuestionId = [...messages].reverse().find((m) => m.role === "user")?.id;

  // A new question scrolls to the top of the view, so it's read first and its answer flows below it.
  useEffect(() => {
    const el = scroller.current;
    if (!el || !lastQuestionId) return;
    const turn = el.querySelector<HTMLElement>(`[data-turn="${lastQuestionId}"]`);
    if (turn) el.scrollTop += turn.getBoundingClientRect().top - el.getBoundingClientRect().top - 16;
    onScroll();
  }, [lastQuestionId]);

  useEffect(() => {
    const el = scroller.current;
    if (el && following.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    input.current?.focus();
    setPeek(null);
  }, [repo.id]);

  const closePeek = useCallback(() => setPeek(null), []);

  const submit = (text = draft) => {
    if (!text.trim() || busy) return;
    void send(text, mode);
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  // Pair each answer with the question that produced it.
  const turns: { question: ChatMessage; answer?: ChatMessage }[] = [];
  for (const m of messages) {
    if (m.role === "user") turns.push({ question: m });
    else if (turns.length) turns[turns.length - 1].answer = m;
  }

  return (
    <div className={`chat-layout${peek ? " with-peek" : ""}`}>
      <section className="chat">
        <div className="chat-scroll" ref={scroller} onScroll={onScroll}>
          <div className="chat-column">
            {turns.length === 0 ? (
              <div className="chat-empty">
                <h2>Ask about {repo.name}</h2>
                <p className="secondary">Answers cite the files and line ranges they use. Click a citation to see the code.</p>
                <ul className="suggestions">
                  {suggestions.map((q) => (
                    <li key={q}>
                      <button onClick={() => submit(q)}>
                        <span>{q}</span>
                        <CornerDownLeft size={14} className="muted" />
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <ol className="turns">
                {turns.map(({ question, answer }, i) => (
                  <li key={question.id} className="turn" data-turn={question.id}>
                    <div className="question" title={question.content}>
                      <span className="question-label">
                        <MessageSquare size={12} /> Question {i + 1}
                      </span>
                      <p className="question-text">{question.content}</p>
                      {answer?.rewrite && (
                        <p className="question-rewrite" title="Your follow-up, rewritten with the conversation's context before searching the code">
                          <span className="muted">Understood as</span> {answer.rewrite}
                        </p>
                      )}
                      {answer?.expansion && (
                        <p className="question-rewrite mono" title="Code terms the model guessed and searched along with the question">
                          <span className="muted">Also searched</span> {answer.expansion}
                        </p>
                      )}
                    </div>
                    {answer && (
                      <div className="answer">
                        {answer.mode === "deep" && (answer.steps?.length || answer.pending) ? (
                          <AgentTrace
                            steps={answer.steps ?? []}
                            live={!!answer.pending && !answer.content}
                            onOpen={(citation) => setPeek({ citation, message: answer })}
                          />
                        ) : null}
                        {answer.sources && (
                          <SourceList sources={answer.sources} modules={answer.modules} active={peek?.message.id === answer.id ? peek.citation : null} onOpen={(citation) => setPeek({ citation, message: answer })} />
                        )}
                        {answer.content ? (
                          <div className={answer.pending ? "streaming" : undefined}>
                            <Markdown text={answer.content} sources={answer.sources} onCite={(citation) => setPeek({ citation, message: answer })} />
                          </div>
                        ) : (
                          answer.pending &&
                          answer.mode !== "deep" && <p className="muted pending">{answer.sources ? `Reading ${answer.sources.length} sources` : `Searching ${repo.chunk_count} chunks`}</p>
                        )}
                        {answer.error && (
                          <p className="answer-error">
                            <AlertCircle size={16} /> {answer.error}
                          </p>
                        )}
                      </div>
                    )}
                  </li>
                ))}
              </ol>
            )}
          </div>
        </div>

        <div className="composer-wrap">
          <div className="composer">
            <textarea
              ref={input}
              rows={1}
              value={draft}
              placeholder={`Ask about ${repo.name}`}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              aria-label="Question"
            />
            <div className="composer-bar">
              <div className="segmented small mode-switch" role="radiogroup" aria-label="Answer mode">
                <button
                  role="radio"
                  aria-checked={mode === "fast"}
                  className={mode === "fast" ? "active" : ""}
                  onClick={() => setMode("fast")}
                  title="One retrieval pass over the code graph, then answer. Quickest."
                >
                  Fast
                </button>
                <button
                  role="radio"
                  aria-checked={mode === "deep"}
                  className={mode === "deep" ? "active" : ""}
                  onClick={() => setMode("deep")}
                  title="An agent searches, reads code and follows calls before answering. Slower, better for multi-step questions."
                >
                  Deep
                </button>
              </div>
              <span className="hint muted">
                <kbd>Enter</kbd> send <kbd>Shift</kbd>
                <kbd>Enter</kbd> new line
              </span>
              {messages.length > 0 && !busy && (
                <button className="icon-button" onClick={clear} title="Clear conversation" aria-label="Clear conversation">
                  <Eraser size={16} />
                </button>
              )}
              {busy ? (
                <button className="button secondary small" onClick={stop}>
                  <Square size={12} /> Stop
                </button>
              ) : (
                <button className="send" onClick={() => submit()} disabled={!draft.trim()} aria-label="Send">
                  <ArrowUp size={16} />
                </button>
              )}
            </div>
          </div>
        </div>
      </section>

      {peek && <SourcePeek repo={repo} citation={peek.citation} sources={peek.message.sources ?? []} onClose={closePeek} />}
    </div>
  );
}
