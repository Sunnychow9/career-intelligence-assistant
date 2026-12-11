// Thin, typed wrapper around the backend API. All network code lives here.

export type DocKind = "resume" | "job";

export interface DocumentInfo {
  id: string;
  kind: DocKind;
  label: string;
  title: string;
  filename: string;
  chars: number;
  chunks: number;
}

export interface FitReport {
  job_id: string;
  job_label: string;
  job_title: string;
  score: number;
  matched_required: string[];
  missing_required: string[];
  matched_preferred: string[];
  missing_preferred: string[];
  extra_skills: string[];
  years_required: number | null;
  years_candidate: number | null;
}

export interface Health {
  status: string;
  llm_mode: "claude" | "offline";
  model: string | null;
  embedder: string;
  documents: number;
}

export interface Source {
  label: string;
  title: string;
  section: string;
  text: string;
  score: number;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/api/health"),
  documents: () => request<DocumentInfo[]>("/api/documents"),
  fit: () => request<FitReport[]>("/api/fit"),
  loadSamples: () => request<DocumentInfo[]>("/api/samples", { method: "POST" }),
  clear: () => request<unknown>("/api/documents", { method: "DELETE" }),
  remove: (id: string) => request<unknown>(`/api/documents/${id}`, { method: "DELETE" }),
  upload: (file: File, kind: DocKind) => {
    const form = new FormData();
    form.append("file", file);
    form.append("kind", kind);
    return request<DocumentInfo>("/api/documents/upload", { method: "POST", body: form });
  },
  paste: (kind: DocKind, text: string, title?: string) =>
    request<DocumentInfo>("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, text, title: title || null }),
    }),
  feedback: (message_id: string, rating: 1 | -1) =>
    request<unknown>("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message_id, rating }),
    }),
};

export type ChatEvent =
  | { event: "meta"; data: { message_id: string; sources: Source[]; routed_jobs: string[]; mode: string } }
  | { event: "delta"; data: { text: string } }
  | { event: "done"; data: { grounded: boolean; cited: string[]; model: string; latency_ms: number } }
  | { event: "error"; data: { message: string } };

/** Parse complete SSE blocks out of a buffer. Returns parsed events and the unconsumed remainder. */
export function parseSse(buffer: string): { events: ChatEvent[]; rest: string } {
  const events: ChatEvent[] = [];
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let event = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event: ")) event = line.slice(7);
      else if (line.startsWith("data: ")) data += line.slice(6);
    }
    if (event && data) events.push({ event, data: JSON.parse(data) } as ChatEvent);
  }
  return { events, rest };
}

/** POST a question and invoke onEvent for each streamed server-sent event. */
export async function streamChat(question: string, history: ChatTurn[], onEvent: (e: ChatEvent) => void, signal?: AbortSignal) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const { events, rest } = parseSse(buffer);
    buffer = rest;
    events.forEach(onEvent);
  }
}
