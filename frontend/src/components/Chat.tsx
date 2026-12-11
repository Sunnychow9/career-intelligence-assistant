import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import { api, streamChat, type ChatTurn, type Source } from "../api";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  grounded?: boolean;
  latencyMs?: number;
  error?: boolean;
  rated?: 1 | -1;
  streaming?: boolean;
}

// crypto.randomUUID only exists on secure origins (https or localhost), so it is
// undefined when the app is opened as http://0.0.0.0:8000 or via a LAN IP.
function newId(): string {
  return typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

const SUGGESTIONS = [
  "Which of these jobs am I the strongest fit for, and why?",
  "What skills am I missing for Job #1?",
  "How does my experience align with Job #2?",
  "Rewrite my top resume bullet to better match Job #3.",
  "What should I study this week to prepare for interviews?",
];

function SourceList({ sources }: { sources: Source[] }) {
  return (
    <details className="sources">
      <summary>{sources.length} sources used</summary>
      <ul>
        {sources.map((s, i) => (
          <li key={i}>
            <div className="src-head">
              <span className={`src-label ${s.label === "Resume" ? "resume" : ""}`}>{s.label}</span>
              <span className="src-section">{s.section}</span>
            </div>
            <p>{s.text}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

interface ChatProps {
  enabled: boolean;
  focusLabel: string | null; // e.g. "Job #2" when the user clicked a fit card
  pending: string | null;
  onPendingConsumed: () => void;
}

function focusedSuggestions(label: string): string[] {
  return [
    `What skills am I missing for ${label}?`,
    `How does my experience align with ${label}?`,
    `Rewrite my top resume bullet to better match ${label}.`,
    `What interview questions should I prepare for ${label}?`,
  ];
}

export function Chat({ enabled, focusLabel, pending, onPendingConsumed }: ChatProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  useEffect(() => {
    if (pending && enabled && !streaming) {
      void ask(pending);
      onPendingConsumed();
    }
    // re-run when streaming ends so a click made mid-answer isn't lost
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending, enabled, streaming]);

  function patch(id: string, update: Partial<Message> | ((m: Message) => Partial<Message>)) {
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...(typeof update === "function" ? update(m) : update) } : m)));
  }

  async function ask(question: string) {
    const q = question.trim();
    if (!q || streaming) return;
    const sendAs = focusLabel && !/\b(job|role|posting|position)\s*#?\s*\d+/i.test(q) ? `${q} (about ${focusLabel})` : q;
    const history: ChatTurn[] = messages.filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content }));
    const userId = newId();
    let assistantId = newId();
    setMessages((ms) => [...ms, { id: userId, role: "user", content: q }, { id: assistantId, role: "assistant", content: "", streaming: true }]);
    setInput("");
    setStreaming(true);
    abort.current = new AbortController();
    try {
      await streamChat(
        sendAs,
        history,
        (e) => {
          if (e.event === "meta") {
            const serverId = e.data.message_id;
            patch(assistantId, { id: serverId, sources: e.data.sources });
            assistantId = serverId;
          } else if (e.event === "delta") {
            patch(assistantId, (m) => ({ content: m.content + e.data.text }));
          } else if (e.event === "done") {
            patch(assistantId, { grounded: e.data.grounded, latencyMs: e.data.latency_ms, streaming: false });
          } else if (e.event === "error") {
            patch(assistantId, { content: e.data.message, error: true, streaming: false });
          }
        },
        abort.current.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") patch(assistantId, { content: (err as Error).message, error: true });
    } finally {
      patch(assistantId, { streaming: false });
      setStreaming(false);
    }
  }

  async function rate(m: Message, rating: 1 | -1) {
    patch(m.id, { rated: rating });
    try {
      await api.feedback(m.id, rating);
    } catch {
      /* feedback is best-effort */
    }
  }

  return (
    <section className="chat">
      <div className="messages">
        {messages.length === 0 && (
          <div className="empty">
            <h3>Ask anything about your fit</h3>
            <p className="muted">{enabled ? "Try one of these:" : "Add your resume and a job posting (or load the samples) to start."}</p>
            <div className="suggestions">
              {(focusLabel ? focusedSuggestions(focusLabel) : SUGGESTIONS).map((s) => (
                <button key={s} disabled={!enabled} onClick={() => ask(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) => (
          <div key={m.id} className={`msg ${m.role} ${m.error ? "error" : ""}`}>
            <div className="bubble">
              {m.role === "assistant" ? (
                m.content ? (
                  <Markdown>{m.content}</Markdown>
                ) : (
                  <span className="typing">
                    <i />
                    <i />
                    <i />
                  </span>
                )
              ) : (
                m.content
              )}
            </div>
            {m.role === "assistant" && !m.streaming && !m.error && m.content && (
              <div className="msg-meta">
                {m.sources && m.sources.length > 0 && <SourceList sources={m.sources} />}
                <div className="meta-row">
                  {m.grounded === false && <span className="warn-tag">No citations: double-check this answer</span>}
                  {m.latencyMs != null && <span className="muted">{(m.latencyMs / 1000).toFixed(1)}s</span>}
                  <button className={`icon-btn ${m.rated === 1 ? "on" : ""}`} title="Helpful" onClick={() => rate(m, 1)}>
                    👍
                  </button>
                  <button className={`icon-btn ${m.rated === -1 ? "on" : ""}`} title="Not helpful" onClick={() => rate(m, -1)}>
                    👎
                  </button>
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={bottom} />
      </div>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          void ask(input);
        }}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void ask(input);
            }
          }}
          placeholder={
            !enabled
              ? "Add documents first"
              : focusLabel
                ? `Ask about ${focusLabel} (click its card again to ask about all jobs)…`
                : "Ask about skill gaps, a specific job (e.g. “Job #2”), or interview prep…"
          }
          disabled={!enabled}
          rows={1}
          maxLength={1000}
        />
        {streaming ? (
          <button type="button" className="secondary" onClick={() => abort.current?.abort()}>
            Stop
          </button>
        ) : (
          <button type="submit" className="primary" disabled={!enabled || !input.trim()}>
            Send
          </button>
        )}
      </form>
    </section>
  );
}
