import { describe, expect, it } from "vitest";
import { correction } from "../audio/original";
import { Clock } from "../clock";
import { NoteFilter } from "../controls/hands";
import { barsToLoop } from "../controls/loop";
import { clampSpeed } from "../controls/transport";
import { Scheduler } from "../scheduler";
import type { Note } from "../song";

// 40 bars of 2 s; four notes per bar, alternating hands, velocities 10..127
const bars = Array.from({ length: 40 }, (_, i) => i * 2);
const notes: Note[] = Array.from({ length: 160 }, (_, i) => ({
  pitch: 48 + (i % 24),
  start: i * 0.5,
  end: i * 0.5 + 0.4,
  velocity: (10 + ((i * 37) % 118)) / 127,
  hand: i % 2 ? "L" : "R",
}));

function harness(filter?: (n: Note) => boolean) {
  const st = { src: 1000 };
  const clock = new Clock(() => st.src);
  const got: { n: Note; time: number; pass: number }[] = [];
  const s = new Scheduler(notes, clock, (n, time) => got.push({ n, time, pass: clock.loopCount }), filter);
  const runFor = (seconds: number, step = 0.025) => {
    const end = st.src + seconds;
    while (st.src < end) {
      s.tick();
      st.src += step + Math.random() * 0.005;
    }
  };
  return { st, clock, s, got, runFor };
}

describe("speed", () => {
  it("note start times equal (noteTime - seekTime) / speed within 1 ms", () => {
    for (const speed of [0.25, 0.5, 0.75, 1.0]) {
      const h = harness();
      h.clock.speed = speed;
      h.clock.seek(13.3);
      const src0 = h.st.src;
      h.clock.play();
      h.s.reset();
      h.runFor(8);
      expect(h.got.length).toBeGreaterThan(0);
      for (const g of h.got) {
        expect(Math.abs(g.time - src0 - (g.n.start - 13.3) / speed), `speed ${speed}`).toBeLessThan(0.001);
      }
      expect(h.got[0].n.start).toBeGreaterThanOrEqual(13.3);
    }
  });

  it("clamps to 0.25x-1x in 0.05 steps", () => {
    expect(clampSpeed(0.1)).toBe(0.25);
    expect(clampSpeed(1.2)).toBe(1);
    expect(clampSpeed(0.62)).toBe(0.6);
  });
});

describe("A–B loop", () => {
  it("bars 17-24 replay exactly the notes in those bars, 5 times, none twice per pass, timed seamlessly", () => {
    const loop = barsToLoop("17-24", bars, 80)!;
    expect(loop).toEqual({ start: 32, end: 48 });
    for (const speed of [1, 0.5]) {
      const h = harness();
      h.clock.speed = speed;
      h.clock.loop = loop;
      h.clock.seek(loop.start);
      const src0 = h.st.src;
      h.clock.play();
      h.s.reset();
      const passLen = (loop.end - loop.start) / speed;
      h.runFor(passLen * 5 - 0.3); // stops before the 6th pass is queued

      const inLoop = notes.filter((n) => n.start >= loop.start && n.start < loop.end);
      for (let pass = 0; pass < 5; pass++) {
        // a note's pass = how many whole loop lengths after the first pass it sounds
        const these = h.got.filter((g) => Math.floor((g.time - src0 + 1e-6) / passLen) === pass);
        expect(these.map((g) => g.n), `pass ${pass} speed ${speed}`).toEqual(inLoop);
        for (const g of these) {
          expect(Math.abs(g.time - (src0 + pass * passLen + (g.n.start - loop.start) / speed))).toBeLessThan(0.001);
        }
      }
      expect(h.got.every((g) => g.n.start >= loop.start && g.n.start < loop.end)).toBe(true);
      expect(h.clock.loopCount).toBe(4);
    }
  });

  it("parses bar ranges", () => {
    expect(barsToLoop("17", bars, 80)).toEqual({ start: 32, end: 34 });
    expect(barsToLoop("39-40", bars, 80)).toEqual({ start: 76, end: 80 });
    expect(barsToLoop("24-17", bars, 80)).toBeNull();
    expect(barsToLoop("x", bars, 80)).toBeNull();
  });

  it("clock wraps and keeps time continuous", () => {
    let src = 0;
    const c = new Clock(() => src);
    c.loop = { start: 10, end: 12 };
    c.seek(11);
    c.play();
    src = 1.5;
    expect(c.now()).toBeCloseTo(10.5);
    expect(c.loopCount).toBe(1);
    c.loop = { start: 10, end: 10.2 }; // too short: ignored
    expect(c.loop).toBeNull();
  });
});

describe("hands and quiet notes", () => {
  it("muting the right hand removes only right-hand notes from scheduling", () => {
    const f = new NoteFilter();
    f.sound.R = false;
    const h = harness(f.audible);
    h.clock.play();
    h.s.reset();
    h.runFor(81);
    expect(h.got.map((g) => g.n)).toEqual(notes.filter((n) => n.hand === "L"));
  });

  it("hiding bars does not change sound; the quiet slider hides and mutes quiet notes", () => {
    const f = new NoteFilter();
    f.visible.L = false;
    expect(notes.every(f.audible)).toBe(true);
    expect(notes.filter(f.shown).every((n) => n.hand === "R")).toBe(true);
    f.visible.L = true;
    f.minVelocity = 40;
    for (const n of notes) {
      const loud = Math.round(n.velocity * 127) >= 40;
      expect(f.audible(n)).toBe(loud);
      expect(f.shown(n)).toBe(loud);
    }
  });
});

describe("original audio sync", () => {
  it("leaves small drift alone, nudges the rate for medium drift, seeks for large", () => {
    expect(correction(0.02, 0.5)).toEqual({ seek: false, rate: 0.5 });
    const behind = correction(-0.05, 0.5);
    expect(behind.seek).toBe(false);
    expect(behind.rate).toBeCloseTo(0.525); // 5% faster to catch up
    expect(correction(0.2, 1).rate).toBeCloseTo(0.95); // ahead: slower, capped at 5%
    expect(correction(-0.5, 1).seek).toBe(true);
  });
});
