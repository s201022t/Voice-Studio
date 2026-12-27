export type Language = "ja" | "en";
export type Issue = { level: "error" | "warning"; text: string };
export type Clip = { id: string; sentence: string; language: Language; seconds: number; issues: Issue[]; accepted: boolean; asr: string | null; mismatch: boolean };
export type Job = {
  id: string;
  status: "queued" | "running" | "stopping" | "stopped" | "failed" | "done";
  progress: { stage?: string; stage_index?: number; stage_count?: number; stage_started?: number; step?: number; steps?: number; ran?: number; sec?: number };
  error: string | null;
};
type Scores = Record<Language, { error: number; similarity: number }>;
export type Profile = { id: string; created: number; variants: Record<Language, "base" | "tuned">; metrics: Record<"base" | "tuned", Scores>; clips: number; seconds: number; held_out_target: boolean };
export type State = { clips: Clip[]; job: Job | null; profile: Profile | null; engine: string };
export type Speech = { id: string; status: "running" | "done" | "failed" | "canceled"; text: string; language: Language; started: number; error: string | null; seconds?: number; engine?: string };

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("アプリ本体に接続できません。Voice Studioを起動し直してください。");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : "処理に失敗しました。");
  return body as T;
}

export const post = <T,>(path: string, body?: unknown) =>
  api<T>(path, { method: "POST", headers: body === undefined ? undefined : { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
