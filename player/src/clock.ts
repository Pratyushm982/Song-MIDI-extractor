// Master song clock driven by an external time source (the AudioContext clock in the app,
// a fake in tests). Song time = anchor + (source time - source anchor) * speed.
// With a loop set, crossing loop.end jumps back to loop.start without losing time.

export interface Loop {
  start: number;
  end: number;
}

export const MIN_LOOP = 0.5; // s; shorter loops would wrap more than once per look-ahead window

export class Clock {
  playing = false;
  loopCount = 0; // increments on every wrap; the scheduler uses it to tell passes apart
  private songAnchor = 0;
  private srcAnchor = 0;
  private _speed = 1;
  private _loop: Loop | null = null;

  constructor(private readonly source: () => number) {}

  get speed(): number {
    return this._speed;
  }

  set speed(s: number) {
    this.rebase();
    this._speed = s;
  }

  get loop(): Loop | null {
    return this._loop;
  }

  set loop(l: Loop | null) {
    this.rebase();
    this._loop = l && l.end - l.start >= MIN_LOOP ? l : null;
  }

  /** Current song time in seconds (wraps inside the loop while playing). */
  now(): number {
    if (!this.playing) return this.songAnchor;
    const l = this._loop;
    let t = this.songAnchor + (this.source() - this.srcAnchor) * this._speed;
    while (l && this.songAnchor < l.end && t >= l.end) {
      this.srcAnchor += (l.end - this.songAnchor) / this._speed;
      this.songAnchor = l.start;
      this.loopCount++;
      t = this.songAnchor + (this.source() - this.srcAnchor) * this._speed;
    }
    return t;
  }

  /** Source (audio-clock) time at which song time t happens in the current pass. */
  toSource(t: number): number {
    return this.srcAnchor + (t - this.songAnchor) / this._speed;
  }

  play(): void {
    if (this.playing) return;
    this.srcAnchor = this.source();
    this.playing = true;
  }

  pause(): void {
    if (!this.playing) return;
    this.rebase();
    this.playing = false;
  }

  seek(t: number): void {
    this.songAnchor = Math.max(0, t);
    this.srcAnchor = this.source();
  }

  private rebase(): void {
    this.songAnchor = this.now();
    this.srcAnchor = this.source();
  }
}
