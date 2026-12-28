import type {
  AskResponse,
  AuthUser,
  HealthStatus,
  RecordingDetail,
  RecordingSummary,
} from "./types";

const TOKEN_KEY = "voicevault_token";

export function getAuthToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setAuthToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const token = getAuthToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (typeof err.detail === "string") detail = err.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthStatus> {
  return parseJson(await fetch("/api/health"));
}

export async function signup(
  name: string,
  email: string,
  password: string
): Promise<{ token: string; user: AuthUser }> {
  return parseJson(
    await fetch("/api/auth/signup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, email, password }),
    })
  );
}

export async function login(
  email: string,
  password: string
): Promise<{ token: string; user: AuthUser }> {
  return parseJson(
    await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    })
  );
}

export async function fetchMe(): Promise<{ auth_required: boolean; user: AuthUser }> {
  return parseJson(await fetch("/api/auth/me", { headers: authHeaders() }));
}

export async function logout(): Promise<void> {
  try {
    await fetch("/api/auth/logout", { method: "POST", headers: authHeaders() });
  } finally {
    setAuthToken(null);
  }
}

export async function listRecordings(): Promise<RecordingSummary[]> {
  const data = await parseJson<{ recordings: RecordingSummary[] }>(
    await fetch("/api/recordings", { headers: authHeaders() })
  );
  return data.recordings;
}

export async function getRecording(id: string): Promise<RecordingDetail> {
  const data = await parseJson<{ recording: RecordingDetail }>(
    await fetch(`/api/recordings/${encodeURIComponent(id)}`, { headers: authHeaders() })
  );
  return data.recording;
}

export async function uploadRecording(
  file: Blob,
  filename: string,
  title: string,
  mode: "lecture" | "meeting",
  background = true
): Promise<RecordingDetail> {
  const form = new FormData();
  form.append("file", file, filename);
  form.append("title", title);
  form.append("mode", mode);
  const url = background ? "/api/recordings?background=true" : "/api/recordings";
  const data = await parseJson<{ recording: RecordingDetail }>(
    await fetch(url, { method: "POST", headers: authHeaders(), body: form })
  );
  return data.recording;
}

export async function renameRecording(
  id: string,
  title: string
): Promise<RecordingDetail> {
  const data = await parseJson<{ recording: RecordingDetail }>(
    await fetch(`/api/recordings/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ title }),
    })
  );
  return data.recording;
}

export async function reanalyzeRecording(id: string): Promise<RecordingDetail> {
  const data = await parseJson<{ recording: RecordingDetail }>(
    await fetch(`/api/recordings/${encodeURIComponent(id)}/reanalyze`, {
      method: "POST",
      headers: authHeaders(),
    })
  );
  return data.recording;
}

export async function deleteRecording(id: string): Promise<void> {
  await parseJson(
    await fetch(`/api/recordings/${encodeURIComponent(id)}`, {
      method: "DELETE",
      headers: authHeaders(),
    })
  );
}

export async function askVault(
  question: string,
  recordingId?: string
): Promise<AskResponse> {
  return parseJson(
    await fetch("/api/rag/ask", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        question,
        recording_id: recordingId ?? null,
      }),
    })
  );
}

export async function fetchMarkdownText(id: string): Promise<string> {
  const res = await fetch(exportMarkdownUrl(id), { headers: authHeaders() });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.text();
}

export function audioUrl(id: string): string {
  const token = getAuthToken();
  const q = token ? `?token=${encodeURIComponent(token)}` : "";
  return `/api/recordings/${encodeURIComponent(id)}/audio${q}`;
}

export function exportMarkdownUrl(id: string): string {
  const token = getAuthToken();
  const q = token ? `?token=${encodeURIComponent(token)}` : "";
  return `/api/recordings/${encodeURIComponent(id)}/export.md${q}`;
}

export function formatTime(sec: number): string {
  const total = Math.max(0, Math.floor(sec));
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}
