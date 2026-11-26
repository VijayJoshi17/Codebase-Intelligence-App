import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { safeStorage, uid } from "../lib/format";
import type { ChatMessage, ChatMode } from "../lib/types";

const HISTORY_FOR_MODEL = 8;
const storageKey = (repoId: string) => `codeintel.chat.${repoId}`;

/** Chat state for one repository: streaming answers, stop, clear, and per-browser persistence. */
export function useChat(repoId: string) {
  const [messages, setMessages] = useState<ChatMessage[]>(() => safeStorage.get(storageKey(repoId), []));
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController | null>(null);

  // Switch conversations when the repo changes.
  useEffect(() => {
    controller.current?.abort();
    setMessages(safeStorage.get(storageKey(repoId), []));
    setBusy(false);
  }, [repoId]);

  useEffect(() => {
    if (!busy) safeStorage.set(storageKey(repoId), messages.slice(-50));
  }, [messages, busy, repoId]);

  const patch = (id: string, update: (m: ChatMessage) => ChatMessage) =>
    setMessages((list) => list.map((m) => (m.id === id ? update(m) : m)));

  const send = useCallback(
    async (question: string, mode: ChatMode = "fast") => {
      const text = question.trim();
      if (!text || busy) return;

      const history = messages
        .filter((m) => !m.error && m.content)
        .slice(-HISTORY_FOR_MODEL)
        .map(({ role, content }) => ({ role, content }));
      const userMsg: ChatMessage = { id: uid(), role: "user", content: text };
      const answerId = uid();
      setMessages((list) => [...list, userMsg, { id: answerId, role: "assistant", content: "", pending: true, mode, steps: [] }]);
      setBusy(true);

      const abort = new AbortController();
      controller.current = abort;
      try {
        for await (const event of api.chat(repoId, text, history, abort.signal, mode)) {
          if (event.type === "rewrite") patch(answerId, (m) => ({ ...m, rewrite: event.question }));
          else if (event.type === "step") patch(answerId, (m) => ({ ...m, steps: [...(m.steps ?? []), event.step] }));
          else if (event.type === "sources") patch(answerId, (m) => ({ ...m, sources: event.sources, modules: event.modules ?? [], expansion: event.expansion }));
          else if (event.type === "token") patch(answerId, (m) => ({ ...m, content: m.content + event.text }));
          else if (event.type === "error") patch(answerId, (m) => ({ ...m, error: event.message }));
        }
      } catch (e) {
        if (!abort.signal.aborted) {
          patch(answerId, (m) => ({ ...m, error: e instanceof Error ? e.message : String(e) }));
        }
      } finally {
        patch(answerId, (m) => ({
          ...m,
          pending: false,
          content: m.content || (abort.signal.aborted && !m.error ? "_Stopped._" : m.content),
        }));
        setBusy(false);
        controller.current = null;
      }
    },
    [busy, messages, repoId],
  );

  const stop = useCallback(() => controller.current?.abort(), []);

  const clear = useCallback(() => {
    controller.current?.abort();
    setMessages([]);
    safeStorage.remove(storageKey(repoId));
  }, [repoId]);

  return { messages, busy, send, stop, clear };
}
