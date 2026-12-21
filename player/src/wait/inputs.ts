// Note input for wait mode: the computer keyboard as a piano (two rows, movable octave) and
// Web MIDI keyboards (Chrome/Edge). Both call `down(pitch)` / `up(pitch)`.

// Physical key codes (layout independent). Bottom row starts at `base`, top row an octave up.
const BOTTOM = ["KeyZ", "KeyS", "KeyX", "KeyD", "KeyC", "KeyV", "KeyG", "KeyB", "KeyH", "KeyN", "KeyJ", "KeyM",
  "Comma", "KeyL", "Period", "Semicolon", "Slash"];
const TOP = ["KeyQ", "Digit2", "KeyW", "Digit3", "KeyE", "KeyR", "Digit5", "KeyT", "Digit6", "KeyY", "Digit7",
  "KeyU", "KeyI", "Digit9", "KeyO", "Digit0", "KeyP"];
export const OCTAVE_DOWN = "ArrowDown";
export const OCTAVE_UP = "ArrowUp";
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export const noteName = (p: number): string => `${NAMES[p % 12]}${Math.floor(p / 12) - 1}`;

export class KeyboardPiano {
  base = 48; // C3: Z..Slash = C3..E4, Q..P = C4..E5

  pitchOf(code: string): number | null {
    const b = BOTTOM.indexOf(code);
    if (b >= 0) return this.base + b;
    const t = TOP.indexOf(code);
    return t >= 0 ? this.base + 12 + t : null;
  }

  isPianoKey(code: string): boolean {
    return this.pitchOf(code) !== null || code === OCTAVE_UP || code === OCTAVE_DOWN;
  }

  shift(octaves: number): void {
    this.base = Math.min(84, Math.max(24, this.base + 12 * octaves));
  }

  range(): string {
    return `${noteName(this.base)}–${noteName(this.base + 28)}`;
  }
}

export interface MidiDevice {
  id: string;
  name: string;
}

/** Web MIDI: lists input devices and forwards note on/off from the chosen one. */
export class MidiInput {
  private access: MIDIAccess | null = null;
  private current: MIDIInput | null = null;

  constructor(
    private readonly down: (pitch: number, velocity: number) => void,
    private readonly up: (pitch: number) => void,
  ) {}

  /** null = this browser has no Web MIDI or the user refused it. */
  async open(): Promise<MidiDevice[] | null> {
    if (typeof navigator === "undefined" || !navigator.requestMIDIAccess) return null;
    try {
      this.access ??= await navigator.requestMIDIAccess();
    } catch {
      return null;
    }
    return [...this.access.inputs.values()].map((i) => ({ id: i.id, name: i.name ?? i.id }));
  }

  select(id: string): void {
    if (this.current) this.current.onmidimessage = null;
    this.current = this.access?.inputs.get(id) ?? null;
    if (this.current) this.current.onmidimessage = (e) => this.handle(e.data);
  }

  /** Exposed for tests: raw MIDI bytes -> down/up. */
  handle(data: Uint8Array | null): void {
    if (!data || data.length < 3) return;
    const kind = data[0] & 0xf0;
    if (kind === 0x90 && data[2] > 0) this.down(data[1], data[2] / 127);
    else if (kind === 0x80 || (kind === 0x90 && data[2] === 0)) this.up(data[1]);
  }
}
