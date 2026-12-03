import { createSseParser } from "./sse";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type Source = { repo: string; path: string; url: string; score: number };

export type ToolCall = {
  id: string;
  name: string;
  args: Record<string, unknown>;
  status: "running" | "ok" | "failed";
};

export type Health = {
  status: string;
  github_user: string;
  model: string;
  indexed_repos: number;
  chunks: number;
};

export type ChatHandlers = {
  onSources: (sources: Source[]) => void;
  onToken: (text: string) => void;
  onToolStart: (call: Omit<ToolCall, "status">) => void;
  onToolEnd: (result: { id: string; ok: boolean }) => void;
  onError: (message: string) => void;
};

export async function fetchHealth(signal?: AbortSignal): Promise<Health> {
  const response = await fetch(`${API_URL}/health`, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`API returned ${response.status}`);
  return response.json();
}

/** POSTs one message and dispatches the server's SSE events until the stream ends. */
export async function streamChat(
  message: string,
  threadId: string,
  handlers: ChatHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, thread_id: threadId }),
    signal,
  });
  if (!response.ok || !response.body) {
    handlers.onError(
      response.status === 422
        ? "That message is too long or empty."
        : `The API returned an error (${response.status}).`,
    );
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parse = createSseParser();
  let finished = false;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const { event, data } of parse(decoder.decode(value, { stream: true }))) {
      if (event === "sources") handlers.onSources(data as Source[]);
      else if (event === "token") handlers.onToken((data as { text: string }).text);
      else if (event === "tool_start") handlers.onToolStart(data as Omit<ToolCall, "status">);
      else if (event === "tool_end") handlers.onToolEnd(data as { id: string; ok: boolean });
      else if (event === "error") {
        finished = true;
        handlers.onError((data as { message: string }).message);
      } else if (event === "done") finished = true;
    }
  }
  if (!finished) handlers.onError("The connection closed before the answer finished.");
}
