import { describe, expect, it } from "vitest";
import { Clock } from "../clock";
import { Scheduler } from "../scheduler";
import type { Note } from "../song";
import { KeyboardPiano, MidiInput } from "../wait/inputs";
import { buildChords, stepClock, WaitMode } from "../wait/waitMode";

const n = (pitch: number, start: number, hand: "R" | "L", dur = 0.4): Note => ({
  pitch,
  start,
  end: start + dur,
  velocity: 0.8,
  hand,
});

// Chord 0 at 1.0: C4 (R) + C3 (L), 20 ms apart. Chord 1 at 2.0: E4 (R). Chord 2 at 3.0: G2 (L).
const NOTES: Note[] = [n(48, 1.0, "L"), n(60, 1.02, "R"), n(64, 2.0, "R"), n(43, 3.0, "L")];

function setup(hands = { R: true, L: true }) {
  let src = 0;
  const clock = new Clock(() => src);
  const wait = new WaitMode();
  wait.enabled = true;
  wait.hands = hands;
  wait.rebuild(NOTES, 0);
  let held = false;
  clock.play();
  /** Advance the audio clock by dt seconds in 10 ms frames, running the wait step each frame. */
  const run = (dt: number) => {
    for (let i = 0; i < Math.round(dt / 0.01); i++) {
      src += 0.01;
      held = stepClock(wait, clock, held);
    }
  };
  const press = (p: number) => {
    const r = wait.press(p, clock.now());
    held = stepClock(wait, clock, held);
    return r;
  };
  return { clock, wait, run, press, isHeld: () => held, advanceSrc: (d: number) => (src += d) };
}

describe("wait mode (Phase 10)", () => {
  it("groups onsets within 30 ms into chords", () => {
    const chords = buildChords(NOTES, () => true);
    expect(chords.map((c) => [c.time, c.pitches])).toEqual([
      [1.0, [48, 60]],
      [2.0, [64]],
      [3.0, [43]],
    ]);
  });

  it("stops exactly at chord N and stays there", () => {
    const s = setup();
    s.run(1.5);
    expect(s.isHeld()).toBe(true);
    expect(s.clock.now()).toBe(1.0);
    s.run(2); // time passes, the song does not move
    expect(s.clock.now()).toBe(1.0);
  });

  it("ignores wrong keys and resumes only when every pitch of the chord is down", () => {
    const s = setup();
    s.run(1.2);
    expect(s.press(50)).toBe("wrong");
    expect(s.isHeld()).toBe(true);
    expect(s.press(60)).toBe("right");
    expect(s.isHeld()).toBe(true); // C3 still missing
    expect(s.press(48)).toBe("right");
    expect(s.isHeld()).toBe(false);
    s.run(0.5);
    expect(s.clock.now()).toBeCloseTo(1.5, 6);
    s.run(1);
    expect(s.clock.now()).toBe(2.0); // next chord
  });

  it("with the left hand off, only right-hand notes are waited for", () => {
    const s = setup({ R: true, L: false });
    expect(s.wait.chords.map((c) => [c.time, c.pitches])).toEqual([
      [1.02, [60]],
      [2.0, [64]],
    ]);
    s.run(1.5);
    expect(s.clock.now()).toBe(1.02);
    s.press(60);
    s.run(1.5);
    expect(s.clock.now()).toBe(2.0);
    s.press(64);
    s.run(1.5);
    expect(s.isHeld()).toBe(false); // no stop at the left-hand G2 at 3.0
    expect(s.clock.now()).toBeCloseTo(3.5, 6);
  });

  it("a key pressed just before its chord counts and the song does not stop", () => {
    const s = setup();
    s.run(0.9);
    s.press(48);
    s.press(60);
    s.run(0.3);
    expect(s.isHeld()).toBe(false);
    expect(s.clock.now()).toBeCloseTo(1.2, 6);
  });

  it("accept partial goes on after any key of the chord", () => {
    const s = setup();
    s.wait.acceptPartial = true;
    s.run(1.2);
    s.press(60);
    expect(s.isHeld()).toBe(false);
  });

  it("does not auto-play the waited-for notes or anything after the pending chord", () => {
    const s = setup({ R: true, L: false });
    const played: number[] = [];
    const sched = new Scheduler(NOTES, s.clock, (x) => played.push(x.pitch), (x) => !s.wait.required(x));
    sched.capNow = () => s.wait.horizon();
    sched.capFrom = (t) => s.wait.firstFrom(t);
    for (let i = 0; i < 400; i++) {
      s.run(0.01);
      sched.tick();
    }
    expect(s.clock.now()).toBe(1.02); // waiting for C4
    expect(played).toEqual([48]); // left hand plays itself; nothing beyond the chord
    s.press(60);
    for (let i = 0; i < 400; i++) {
      s.run(0.01);
      sched.tick();
    }
    expect(played).toEqual([48]); // E4 is the player's, G2 at 3.0 not reached yet (held at 2.0)
    s.press(64);
    for (let i = 0; i < 150; i++) {
      s.run(0.01);
      sched.tick();
    }
    expect(played).toEqual([48, 43]);
  });

  it("works with speed and a loop: waits at the loop's chords on every pass", () => {
    const s = setup({ R: true, L: false });
    s.clock.speed = 0.5;
    s.clock.loop = { start: 0.5, end: 2.5 };
    let stops = 0;
    for (let pass = 0; pass < 3; pass++) {
      for (const p of [60, 64]) {
        s.run(5);
        expect(s.isHeld()).toBe(true);
        stops++;
        s.press(p);
      }
      const before = s.clock.loopCount;
      while (s.clock.loopCount === before) s.run(0.01);
      s.wait.reset(s.clock.loop!.start); // what main.ts does on a wrap
    }
    expect(stops).toBe(6);
  });

  it("maps computer keys to pitches and shifts octaves", () => {
    const kb = new KeyboardPiano();
    expect(kb.pitchOf("KeyZ")).toBe(48);
    expect(kb.pitchOf("KeyS")).toBe(49);
    expect(kb.pitchOf("KeyQ")).toBe(60);
    expect(kb.pitchOf("KeyP")).toBe(76);
    expect(kb.pitchOf("KeyA")).toBeNull();
    kb.shift(1);
    expect(kb.pitchOf("KeyZ")).toBe(60);
    kb.shift(10);
    expect(kb.base).toBe(84);
    expect(kb.range()).toBe("C6–E8");
  });

  it("reads MIDI note on/off, including note-on with velocity 0", () => {
    const ev: string[] = [];
    const m = new MidiInput(
      (p) => ev.push(`down ${p}`),
      (p) => ev.push(`up ${p}`),
    );
    m.handle(new Uint8Array([0x90, 60, 100]));
    m.handle(new Uint8Array([0x90, 60, 0]));
    m.handle(new Uint8Array([0x91, 62, 50]));
    m.handle(new Uint8Array([0x80, 62, 0]));
    m.handle(new Uint8Array([0xb0, 64, 127])); // sustain pedal: ignored
    expect(ev).toEqual(["down 60", "up 60", "down 62", "up 62"]);
  });

  it("MIDI open() reports 'not available' when the browser has no Web MIDI", async () => {
    const m = new MidiInput(
      () => {},
      () => {},
    );
    expect(await m.open()).toBeNull();
  });
});
