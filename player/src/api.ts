// Backend calls (Phase 9). Same origin in production; Vite proxies /api in dev.

export interface SongEntry {
  id: string;
  name: string;
  models: string[];
  has_audio: boolean;
}

export interface JobView {
  id: string;
  status: "queued" | "running" | "done" | "error";
  stage: string;
  step?: number;
  steps?: number;
  error?: string;
  seconds?: number;
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${r.status}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  models: () => fetch("/api/models").then((r) => json<{ default: string; models: string[] }>(r)),
  songs: () => fetch("/api/songs").then((r) => json<SongEntry[]>(r)),
  status: (id: string) => fetch(`/api/songs/${encodeURIComponent(id)}`).then((r) => json<JobView>(r)),
  upload: (file: File, model: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model", model);
    return fetch("/api/songs", { method: "POST", body: form }).then((r) => json<JobView>(r));
  },
  midi: async (id: string, model?: string) => {
    const q = model ? `?model=${encodeURIComponent(model)}` : "";
    const r = await fetch(`/api/songs/${encodeURIComponent(id)}/midi${q}`);
    if (!r.ok) throw new Error(`no MIDI (HTTP ${r.status})`);
    return r.arrayBuffer();
  },
  audioUrl: (id: string) => `/api/songs/${encodeURIComponent(id)}/audio`,
  remove: (id: string) => fetch(`/api/songs/${encodeURIComponent(id)}`, { method: "DELETE" }).then((r) => json(r)),
};

/** Poll a job until it is done or failed; `onProgress` sees every status. */
export async function waitForJob(
  id: string,
  onProgress: (j: JobView) => void,
  status: (id: string) => Promise<JobView> = api.status,
  intervalMs = 1000,
): Promise<JobView> {
  for (;;) {
    const j = await status(id);
    onProgress(j);
    if (j.status === "done" || j.status === "error") return j;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}
