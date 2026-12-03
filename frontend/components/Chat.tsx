"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { fetchHealth, streamChat, type Health, type Source, type ToolCall } from "@/lib/api";

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  tools: ToolCall[];
  sources: Source[];
  error?: string;
};

const SUGGESTIONS = [
  "Which of my projects use Databricks, and for what?",
  "What changed most recently across my repos?",
  "Summarize the architecture of card-payments-lakehouse.",
  "Which repos have open issues?",
];

const TOOL_LABELS: Record<string, string> = {
  search_code_and_docs: "Searching code and docs",
  list_repositories: "Listing repositories",
  read_file: "Reading file",
  list_recent_commits: "Checking recent commits",
  list_issues: "Checking issues",
};

function newId(): string {
  return crypto.randomUUID().replaceAll("-", "");
}

function toolDetail(call: ToolCall): string {
  const { query, repo, path } = call.args as { query?: string; repo?: string; path?: string };
  if (query) return repo ? `${query} in ${repo}` : query;
  if (repo && path) return `${repo}/${path}`;
  return repo ?? "";
}

export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  const threadId = useRef<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then(setHealth)
      .catch(() => {
        if (!controller.signal.aborted) setOffline(true);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  function patch(id: string, update: (message: Message) => Message) {
    setMessages((all) => all.map((m) => (m.id === id ? update(m) : m)));
  }

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    threadId.current ??= newId();

    setInput("");
    setBusy(true);
    const answerId = newId();
    const patchAnswer = (update: (message: Message) => Message) => patch(answerId, update);
    setMessages((all) => [
      ...all,
      { id: newId(), role: "user", text: question, tools: [], sources: [] },
      { id: answerId, role: "assistant", text: "", tools: [], sources: [] },
    ]);

    const controller = new AbortController();
    abort.current = controller;
    try {
      await streamChat(
        question,
        threadId.current,
        {
          onSources: (sources) => patchAnswer((m) => ({ ...m, sources })),
          onToken: (token) => patchAnswer((m) => ({ ...m, text: m.text + token })),
          onToolStart: (call) =>
            patchAnswer((m) => ({ ...m, tools: [...m.tools, { ...call, status: "running" }] })),
          onToolEnd: ({ id, ok }) =>
            patchAnswer((m) => ({
              ...m,
              tools: m.tools.map((t) => (t.id === id ? { ...t, status: ok ? "ok" : "failed" } : t)),
            })),
          onError: (error) => patchAnswer((m) => ({ ...m, error })),
        },
        controller.signal,
      );
    } catch {
      if (!controller.signal.aborted) {
        patchAnswer((m) => ({ ...m, error: "Can't reach the API. Is the backend running?" }));
      }
    } finally {
      // A stopped or failed turn must not leave tool chips spinning.
      patchAnswer((m) => ({
        ...m,
        tools: m.tools.map((t) => (t.status === "running" ? { ...t, status: "failed" } : t)),
      }));
      setBusy(false);
      abort.current = null;
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void send(input);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send(input);
    }
  }

  function newChat() {
    abort.current?.abort();
    threadId.current = null;
    setMessages([]);
  }

  const status = offline
    ? { tone: "bad", text: "API offline" }
    : !health
      ? { tone: "idle", text: "Connecting" }
      : health.chunks === 0
        ? { tone: "warn", text: "Index is empty: run the ingest step" }
        : { tone: "good", text: `${health.indexed_repos} repos indexed` };

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>Repo Assistant</h1>
          <p className="subtitle">
            {health ? `github.com/${health.github_user}` : "Ask about your repositories"}
          </p>
        </div>
        <div className="topbar-right">
          <span className={`status status-${status.tone}`}>{status.text}</span>
          {messages.length > 0 && (
            <button type="button" className="ghost" onClick={newChat}>
              New chat
            </button>
          )}
        </div>
      </header>

      <main className="thread" aria-live="polite">
        {messages.length === 0 ? (
          <section className="empty">
            <h2>What do you want to know about your code?</h2>
            <p>
              Answers come from an index of your READMEs, docs and source files, plus live GitHub
              lookups for commits, issues and files.
            </p>
            <ul className="suggestions">
              {SUGGESTIONS.map((suggestion) => (
                <li key={suggestion}>
                  <button type="button" onClick={() => void send(suggestion)} disabled={busy}>
                    {suggestion}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ) : (
          messages.map((message, index) => (
            <MessageView
              key={message.id}
              message={message}
              streaming={busy && index === messages.length - 1}
            />
          ))
        )}
        <div ref={bottom} />
      </main>

      <form className="composer" onSubmit={onSubmit}>
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <textarea
          id="question"
          rows={1}
          maxLength={4000}
          placeholder="Ask about your repos"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={onKeyDown}
        />
        {busy ? (
          <button type="button" className="send stop" onClick={() => abort.current?.abort()}>
            Stop
          </button>
        ) : (
          <button type="submit" className="send" disabled={!input.trim()}>
            Send
          </button>
        )}
      </form>
    </div>
  );
}

function MessageView({ message, streaming }: { message: Message; streaming: boolean }) {
  if (message.role === "user") {
    return (
      <article className="message user">
        <p>{message.text}</p>
      </article>
    );
  }

  const waiting = streaming && !message.text && message.tools.every((t) => t.status !== "running");

  return (
    <article className="message assistant">
      {message.tools.length > 0 && (
        <ul className="tools">
          {message.tools.map((call) => (
            <li key={call.id} className={`tool tool-${call.status}`}>
              <span className="tool-dot" aria-hidden="true" />
              <span>{TOOL_LABELS[call.name] ?? call.name}</span>
              {toolDetail(call) && <code>{toolDetail(call)}</code>}
              {call.status === "failed" && <span className="tool-note">failed</span>}
            </li>
          ))}
        </ul>
      )}

      {waiting && <p className="thinking">Thinking</p>}

      {message.text && (
        <div className="markdown">
          <Markdown
            remarkPlugins={[remarkGfm]}
            components={{
              a: ({ children, href }) => (
                <a href={href} target="_blank" rel="noreferrer noopener">
                  {children}
                </a>
              ),
            }}
          >
            {message.text}
          </Markdown>
        </div>
      )}

      {message.error && <p className="error">{message.error}</p>}

      {!streaming && message.sources.length > 0 && !message.error && (
        <details className="sources">
          <summary>
            {message.sources.length} retrieved {message.sources.length === 1 ? "source" : "sources"}
          </summary>
          <ul>
            {message.sources.map((source) => (
              <li key={`${source.repo}/${source.path}`}>
                <a href={source.url} target="_blank" rel="noreferrer noopener">
                  {source.repo}/{source.path}
                </a>
                <span className="score">{source.score.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  );
}
