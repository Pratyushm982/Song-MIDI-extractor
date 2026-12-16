// Look-ahead scheduler: every tick, hands notes that start within the next `lookahead`
// seconds of song time to `play` with their exact audio-clock time. Each note goes out once
// per pass; seek/pause/speed changes call reset(). With a loop, the window that runs past
// loop.end continues from loop.start, timed for the next pass, so the wrap is seamless.
// Wait mode caps the window at the pending chord (capNow) and, for the next loop pass, at the
// first chord from loop.start (capFrom), so nothing after a chord sounds before it is played.
import type { Clock } from "./clock";
import type { Note } from "./song";

export type PlayFn = (note: Note, sourceTime: number, sourceDuration: number) => void;

export class Scheduler {
  private cursor = 0; // index of the next note to schedule
  private wrapGen: number | null = null; // clock.loopCount when we scheduled into the next pass
  private wrapBase = 0; // source time of the next pass's loop.start
  lookahead = 0.15; // song seconds
  capNow: () => number = () => Infinity;
  capFrom: (t: number) => number = () => Infinity;

  constructor(
    private notes: Note[], // sorted by start
    private readonly clock: Clock,
    private readonly play: PlayFn,
    public filter: (n: Note) => boolean = () => true,
  ) {}

  setNotes(notes: Note[]): void {
    this.notes = notes;
    this.reset();
  }

  /** Call after seek/pause/speed/loop changes: next tick starts from the clock's current time. */
  reset(): void {
    this.cursor = this.firstAtOrAfter(this.clock.now());
    this.wrapGen = null;
  }

  tick(): void {
    if (!this.clock.playing) return;
    const now = this.clock.now();
    const speed = this.clock.speed;
    const loop = this.clock.loop;
    if (this.wrapGen !== null && this.clock.loopCount > this.wrapGen) this.wrapGen = null; // clock caught up
    const until = Math.min(now + this.lookahead * speed, this.capNow());

    if (this.wrapGen === null) {
      const inLoop = loop !== null && now < loop.end;
      this.scheduleUntil(inLoop ? Math.min(until, loop.end) : until, (t) => this.clock.toSource(t), speed);
      if (inLoop && until >= loop.end) {
        this.wrapGen = this.clock.loopCount;
        this.wrapBase = this.clock.toSource(loop.end);
        this.cursor = this.firstAtOrAfter(loop.start);
      }
    }
    if (this.wrapGen !== null && loop) {
      const base = this.wrapBase;
      const nextUntil = Math.min(loop.start + (until - loop.end), loop.end, this.capFrom(loop.start));
      this.scheduleUntil(nextUntil, (t) => base + (t - loop.start) / speed, speed);
    }
  }

  private scheduleUntil(until: number, toSource: (t: number) => number, speed: number): void {
    while (this.cursor < this.notes.length && this.notes[this.cursor].start < until) {
      const n = this.notes[this.cursor++];
      if (this.filter(n)) this.play(n, toSource(n.start), (n.end - n.start) / speed);
    }
  }

  private firstAtOrAfter(t: number): number {
    let lo = 0;
    let hi = this.notes.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.notes[mid].start < t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
}
