// Transport bar: open MIDI/audio, play/pause, seek bar, jump to mm:ss or bar, speed, audio mix.
// Shortcuts: space play/pause, left/right seek 5 s, [ ] speed -/+ 0.05, L loop on/off.
// In wait mode the computer-keyboard piano keys win over shortcuts (`reserved`).

export interface TransportHandlers {
  open(file: File): void;
  toggle(): void;
  seek(t: number): void;
  seekBar(bar: number): void; // 1-based
  seekBy(dt: number): void;
  speed(s: number): void;
  openAudio(file: File): void;
  mix(original: number): void; // 0 = piano only, 1 = original only
  loopToggle(): void;
  reserved?(code: string): boolean; // keys currently used as piano keys
}

export const SPEED_MIN = 0.25;
export const SPEED_MAX = 1;
export const clampSpeed = (s: number): number =>
  Math.min(SPEED_MAX, Math.max(SPEED_MIN, Math.round(s * 20) / 20));

/** "83", "1:23" or "1:23.5" -> seconds; null if not a time. */
export function parseTime(text: string): number | null {
  const m = text.trim().match(/^(?:(\d+):)?(\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const secs = Number(m[2]);
  if (m[1] !== undefined && secs >= 60) return null;
  return (m[1] ? Number(m[1]) * 60 : 0) + secs;
}

export function formatTime(t: number): string {
  const s = Math.max(0, Math.floor(t));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export class Transport {
  private playBtn: HTMLButtonElement;
  private seekBar: HTMLInputElement;
  private timeLabel: HTMLSpanElement;
  private status: HTMLSpanElement;
  private dragging = false;
  private speedInput: HTMLInputElement;
  private speedLabel: HTMLSpanElement;
  private mixInput: HTMLInputElement;

  constructor(root: HTMLElement, h: TransportHandlers) {
    root.innerHTML = `
      <label class="btn">Open MIDI<input type="file" accept=".mid,.midi,audio/midi" hidden></label>
      <button class="btn play" disabled>Play</button>
      <span class="time">0:00 / 0:00</span>
      <input class="seek" type="range" min="0" max="0" step="0.01" value="0" disabled>
      <form class="jump-time"><input placeholder="mm:ss" size="6" aria-label="Jump to time"></form>
      <form class="jump-bar"><input placeholder="bar" size="4" aria-label="Jump to bar"></form>
      <label>Speed <input class="speed" type="range" min="${SPEED_MIN}" max="${SPEED_MAX}" step="0.05" value="1">
        <span class="speed-v">1.00x</span></label>
      <label class="btn">Open audio<input class="audio-file" type="file" accept="audio/*" hidden></label>
      <label title="Piano vs original audio">Mix <input class="mix" type="range" min="0" max="1" step="0.05" value="0.5" disabled></label>
      <span class="status"></span>`;
    const q = <T extends Element>(s: string) => root.querySelector(s) as T;
    this.playBtn = q("button.play");
    this.seekBar = q("input.seek");
    this.timeLabel = q("span.time");
    this.status = q("span.status");

    this.speedInput = q("input.speed");
    this.speedLabel = q("span.speed-v");
    this.mixInput = q("input.mix");
    this.speedInput.addEventListener("input", () => h.speed(Number(this.speedInput.value)));
    this.mixInput.addEventListener("input", () => h.mix(Number(this.mixInput.value)));
    q<HTMLInputElement>("input.audio-file").addEventListener("change", (e) => {
      const f = (e.target as HTMLInputElement).files?.[0];
      if (f) h.openAudio(f);
    });
    q<HTMLInputElement>("input[type=file]").addEventListener("change", (e) => {
      const f = (e.target as HTMLInputElement).files?.[0];
      if (f) h.open(f);
    });
    this.playBtn.addEventListener("click", () => h.toggle());
    this.seekBar.addEventListener("input", () => {
      this.dragging = true;
      h.seek(Number(this.seekBar.value));
    });
    this.seekBar.addEventListener("change", () => (this.dragging = false));
    q<HTMLFormElement>("form.jump-time").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = (e.target as HTMLFormElement).querySelector("input")!;
      const t = parseTime(input.value);
      if (t !== null) h.seek(t);
      input.blur();
    });
    q<HTMLFormElement>("form.jump-bar").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = (e.target as HTMLFormElement).querySelector("input")!;
      const bar = parseInt(input.value, 10);
      if (bar >= 1) h.seekBar(bar);
      input.blur();
    });
    window.addEventListener("keydown", (e) => {
      const target = e.target as HTMLElement;
      if (target.tagName === "INPUT" && (target as HTMLInputElement).type !== "range") return;
      const speed = Number(this.speedInput.value);
      const actions: Record<string, () => void> = {
        Space: () => h.toggle(),
        ArrowLeft: () => h.seekBy(-5),
        ArrowRight: () => h.seekBy(5),
        BracketLeft: () => h.speed(clampSpeed(speed - 0.05)),
        BracketRight: () => h.speed(clampSpeed(speed + 0.05)),
        KeyL: () => h.loopToggle(),
      };
      const act = actions[e.code];
      if (!act || h.reserved?.(e.code)) return;
      e.preventDefault();
      act();
    });
  }

  setReady(ready: boolean, duration: number): void {
    this.playBtn.disabled = !ready;
    this.seekBar.disabled = !ready;
    this.seekBar.max = String(duration);
  }

  showSpeed(s: number): void {
    this.speedInput.value = String(s);
    this.speedLabel.textContent = `${s.toFixed(2)}x`;
  }

  enableMix(): void {
    this.mixInput.disabled = false;
  }

  setStatus(text: string): void {
    this.status.textContent = text;
  }

  update(now: number, duration: number, bar: number, playing: boolean): void {
    this.playBtn.textContent = playing ? "Pause" : "Play";
    this.timeLabel.textContent = `${formatTime(now)} / ${formatTime(duration)}  bar ${bar}`;
    if (!this.dragging) this.seekBar.value = String(now);
  }
}
