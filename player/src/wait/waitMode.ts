// Wait mode (Phase 10): the song stops at each chord of the practised hands until the player
// presses its keys. Pure state; main.ts turns "hold" into clock pause/seek and resumes on "go".
import type { Clock } from "../clock";
import type { Hand, Note } from "../song";

export interface Chord {
  time: number;
  pitches: number[];
  hands: Hand[]; // hand of each pitch, for lighting the keys to press
}

export const CHORD_WINDOW = 0.03; // s; onsets this close count as one chord
export const EARLY = 0.2; // s of song time a key may be pressed before its chord arrives

/** Groups the notes that pass `required` into chords (notes sorted by start). */
export function buildChords(notes: Note[], required: (n: Note) => boolean): Chord[] {
  const chords: Chord[] = [];
  for (const n of notes) {
    if (!required(n)) continue;
    const last = chords[chords.length - 1];
    if (last && n.start - last.time <= CHORD_WINDOW) {
      if (!last.pitches.includes(n.pitch)) {
        last.pitches.push(n.pitch);
        last.hands.push(n.hand);
      }
    } else chords.push({ time: n.start, pitches: [n.pitch], hands: [n.hand] });
  }
  return chords;
}

export type PressResult = "right" | "wrong" | "free";

export class WaitMode {
  enabled = false;
  acceptPartial = false; // a computer keyboard cannot press some chords (key ghosting)
  hands: Record<Hand, boolean> = { R: true, L: true };
  chords: Chord[] = [];
  pending = 0; // index of the next chord to play
  holding = false; // the clock is stopped at chords[pending]
  private got = new Set<number>(); // pitches of the pending chord pressed so far

  constructor(private readonly visible: (n: Note) => boolean = () => true) {}

  /** Notes the player must press (not auto-played while wait mode is on). */
  required = (n: Note): boolean => this.enabled && this.hands[n.hand] && this.visible(n);

  rebuild(notes: Note[], now: number): void {
    this.chords = buildChords(notes, this.required);
    this.reset(now);
  }

  /** After seek, loop wrap or any change: wait for the first chord at or after t. */
  reset(t: number): void {
    let lo = 0;
    let hi = this.chords.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.chords[mid].time < t - 1e-6) lo = mid + 1;
      else hi = mid;
    }
    this.pending = lo;
    this.holding = false;
    this.got.clear();
  }

  next(): Chord | null {
    return this.enabled ? (this.chords[this.pending] ?? null) : null;
  }

  /** Song time the auto-play scheduler must not pass (the pending chord). */
  horizon(): number {
    return this.next()?.time ?? Infinity;
  }

  /** First chord time at or after t (for scheduling the next loop pass). */
  firstFrom(t: number): number {
    if (!this.enabled) return Infinity;
    return this.chords.find((c) => c.time >= t - 1e-6)?.time ?? Infinity;
  }

  satisfied(): boolean {
    const c = this.next();
    if (!c) return true;
    return this.acceptPartial ? this.got.size > 0 : c.pitches.every((p) => this.got.has(p));
  }

  /** Each frame while playing: true = stop the clock at next().time and wait. */
  update(now: number): boolean {
    const c = this.next();
    if (!c || now < c.time) return false;
    if (this.satisfied()) {
      this.advance(); // pressed early enough: no stop
      return false;
    }
    this.holding = true;
    return true;
  }

  /** A key went down. While holding, "right" may complete the chord: check satisfied(). */
  press(pitch: number, now: number): PressResult {
    const c = this.next();
    if (!c) return "free";
    const inChord = c.pitches.includes(pitch);
    if (this.holding || c.time - now <= EARLY) {
      if (inChord) {
        this.got.add(pitch);
        return "right";
      }
      return this.holding ? "wrong" : "free";
    }
    return "free";
  }

  advance(): void {
    this.pending++;
    this.holding = false;
    this.got.clear();
  }
}

/** One wait-mode step for a clock that is playing or held. Returns the new `held` state:
 * stops the clock exactly at the pending chord, and starts it again once the chord is played. */
export function stepClock(wait: WaitMode, clock: Clock, held: boolean): boolean {
  if (!clock.playing && !held) return false;
  const hold = wait.update(clock.now());
  if (hold && !held) {
    const c = wait.next()!;
    clock.pause();
    clock.seek(c.time);
    return true;
  }
  if (!hold && held) {
    clock.play();
    return false;
  }
  return held;
}
