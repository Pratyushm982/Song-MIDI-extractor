// Songs panel (Phase 9): upload a song, follow its progress, re-open or delete past songs.
// Hidden when no backend answers (the player still works with plain MIDI files).
import { api, type JobView, type SongEntry, waitForJob } from "../api";

export interface LibraryHandlers {
  open: (song: SongEntry) => void;
  status: (text: string) => void;
}

export function stageText(j: JobView): string {
  if (j.status === "error") return `Failed: ${j.error}`;
  if (j.status === "done") return `Done in ${j.seconds ?? "?"} s`;
  const step = j.step && j.steps ? ` (${j.step}/${j.steps})` : "";
  return `${j.stage}${step}, ${j.seconds ?? 0} s`;
}

export class LibraryPanel {
  private panel: HTMLDivElement;
  private list: HTMLUListElement;
  private progress: HTMLSpanElement;
  private model: HTMLSelectElement;
  private busy = false;

  constructor(button: HTMLElement, host: HTMLElement, private h: LibraryHandlers) {
    host.insertAdjacentHTML(
      "beforeend",
      `<div class="library" hidden>
        <div class="row"><label class="btn">Upload song<input type="file" accept="audio/*" hidden></label>
          <span class="progress"></span></div>
        <details><summary>Advanced</summary>Model <select class="model"></select></details>
        <ul></ul></div>`,
    );
    this.panel = host.querySelector(".library")!;
    this.list = this.panel.querySelector("ul")!;
    this.progress = this.panel.querySelector(".progress")!;
    this.model = this.panel.querySelector(".model")!;
    button.addEventListener("click", () => this.toggle());
    this.panel.querySelector<HTMLInputElement>("input[type=file]")!.addEventListener("change", (e) => {
      const input = e.target as HTMLInputElement;
      const f = input.files?.[0];
      input.value = "";
      if (f) void this.upload(f);
    });
  }

  /** Returns false when no backend is running. */
  async init(): Promise<boolean> {
    try {
      const m = await api.models();
      this.model.innerHTML = m.models
        .map((x) => `<option value="${x}"${x === m.default ? " selected" : ""}>${x}</option>`)
        .join("");
      await this.refresh();
      return true;
    } catch {
      return false;
    }
  }

  toggle(show = this.panel.hidden): void {
    this.panel.hidden = !show;
    if (show) void this.refresh();
  }

  async refresh(): Promise<void> {
    const songs = await api.songs();
    this.list.replaceChildren(
      ...songs.map((s) => {
        const li = document.createElement("li");
        li.innerHTML = `<span class="name"></span> <button class="open">Open</button> <button class="del">Delete</button>`;
        li.querySelector(".name")!.textContent = s.name + (s.has_audio ? "" : " (MIDI only)");
        li.querySelector(".open")!.addEventListener("click", () => {
          this.toggle(false);
          this.h.open(s);
        });
        li.querySelector(".del")!.addEventListener("click", async () => {
          if (!confirm(`Delete "${s.name}" and its MIDI and audio? This cannot be undone.`)) return;
          await api.remove(s.id).catch((e) => this.h.status(String(e)));
          await this.refresh();
        });
        return li;
      }),
    );
    if (!songs.length) this.list.innerHTML = "<li>No songs yet. Upload one.</li>";
  }

  private async upload(f: File): Promise<void> {
    if (this.busy) return this.h.status("One song at a time: wait for the current one.");
    this.busy = true;
    try {
      this.progress.textContent = `Uploading ${f.name}...`;
      const job = await api.upload(f, this.model.value);
      const end = await waitForJob(job.id, (j) => (this.progress.textContent = stageText(j)));
      if (end.status === "done") {
        const songs = await api.songs();
        const s = songs.find((x) => x.id === end.id);
        await this.refresh();
        if (s) {
          this.toggle(false);
          this.h.open(s);
        }
      }
    } catch (e) {
      this.progress.textContent = `Upload failed: ${(e as Error).message}`;
    } finally {
      this.busy = false;
    }
  }
}
