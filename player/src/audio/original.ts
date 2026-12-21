// The original song audio, kept in sync with the MIDI clock: same speed via playbackRate with
// preservesPitch; small drift is corrected by nudging the rate, large jumps (> 0.3 s) by seeking.
import type { Clock } from "../clock";

export const MAX_DRIFT = 0.03; // s; inside this the audio counts as in sync
export const HARD_SEEK = 0.3; // s; beyond this jump, inside it nudge the playback rate
export const MIN_RATE = 0.25; // below this the original is muted (set from the manual 0.25x test)
const MAX_NUDGE = 0.05; // at most 5% faster/slower while catching up (preservesPitch keeps the key)

/** How to correct drift (audio - song, seconds): seek, or play at `rate` until back in sync. */
export function correction(drift: number, speed: number): { seek: boolean; rate: number } {
  if (Math.abs(drift) > HARD_SEEK) return { seek: true, rate: speed };
  if (Math.abs(drift) <= MAX_DRIFT) return { seek: false, rate: speed };
  const nudge = Math.max(-MAX_NUDGE, Math.min(MAX_NUDGE, -drift)); // 50 ms behind -> 5% faster
  return { seek: false, rate: speed * (1 + nudge) };
}

export class OriginalAudio {
  readonly el = new Audio();
  loaded = false;
  enabled = true;
  lastDrift = 0;
  resyncs = 0;

  constructor(private readonly clock: Clock) {
    this.el.preservesPitch = true;
    this.el.preload = "auto";
  }

  load(src: string): void {
    this.el.src = src;
    this.loaded = true;
    this.sync(true);
  }

  /** Next song has no original: stop and forget the old one. */
  unload(): void {
    this.el.pause();
    this.el.removeAttribute("src");
    this.el.load();
    this.loaded = false;
  }

  set volume(v: number) {
    this.el.volume = Math.min(1, Math.max(0, v));
  }

  /** Call with force on play/pause/seek/speed/loop changes, and periodically while playing. */
  sync(force = false): void {
    if (!this.loaded) return;
    const playing = this.clock.playing && this.enabled && this.clock.speed >= MIN_RATE;
    const t = this.clock.now();
    if (!playing) {
      if (!this.el.paused) this.el.pause();
      if (force) this.el.currentTime = t;
      return;
    }
    this.lastDrift = this.el.currentTime - t;
    const c = correction(this.lastDrift, this.clock.speed);
    if (force || c.seek) {
      this.el.currentTime = t;
      this.el.playbackRate = this.clock.speed;
      if (!force) this.resyncs++;
    } else if (Math.abs(this.el.playbackRate - c.rate) > 1e-6) {
      this.el.playbackRate = c.rate;
    }
    if (this.el.paused) void this.el.play().catch(() => undefined);
  }
}
