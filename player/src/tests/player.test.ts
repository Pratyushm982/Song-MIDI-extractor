import { Midi } from "@tonejs/midi";
import { describe, expect, it } from "vitest";
import { Clock } from "../clock";
import { parseTime } from "../controls/transport";
import { HIGH, keyLayout, LOW, timeToY } from "../render/layout";
import { litKeys, RELEASE, shownEnd } from "../render/notes";
import { Scheduler } from "../scheduler";
import { barAt, type Note, songFromBytes } from "../song";

/** Fixture MIDI built in memory: 120 bpm, 3/4 from bar 3 (tick 2 * 4 beats). */
function fixture(tracks: { name: string; notes: [number, number, number][] }[], channel9 = false): Uint8Array {
  const midi = new Midi();
  midi.header.setTempo(120);
  midi.header.timeSignatures.push({ ticks: 0, timeSignature: [4, 4] });
  midi.header.timeSignatures.push({ ticks: midi.header.ppq * 8, timeSignature: [3, 4] });
  midi.header.update();
  tracks.forEach((t, i) => {
    const tr = midi.addTrack();
    tr.name = t.name;
    tr.channel = channel9 && i === tracks.length - 1 ? 9 : i;
    for (const [pitch, time, dur] of t.notes) tr.addNote({ midi: pitch, time, duration: dur, velocity: 0.8 });
  });
  return midi.toArray();
}

describe("layout", () => {
  it("maps all 88 keys without overlap", () => {
    const keys = keyLayout(1040);
    expect(keys).toHaveLength(88);
    expect(keys[0].pitch).toBe(LOW);
    expect(keys[87].pitch).toBe(HIGH);
    const whites = keys.filter((k) => !k.black);
    const blacks = keys.filter((k) => k.black);
    expect(whites).toHaveLength(52);
    expect(blacks).toHaveLength(36);
    for (const group of [whites, blacks]) {
      for (let i = 1; i < group.length; i++) expect(group[i].x).toBeGreaterThanOrEqual(group[i - 1].x + group[i - 1].w - 1e-9);
    }
    expect(whites[51].x + whites[51].w).toBeCloseTo(1040);
  });

  it("puts a note's bottom edge on the keyboard line exactly at its start time", () => {
    expect(timeToY(12.5, 12.5, 600, 180)).toBe(600);
    expect(timeToY(13.5, 12.5, 600, 180)).toBe(420); // one second early = 180 px above
    expect(timeToY(12.0, 12.5, 600, 180)).toBe(690); // already past
  });
});

describe("song model", () => {
  it("reads hands from named tracks, the tempo map and bar times", () => {
    const s = songFromBytes(
      fixture([
        { name: "Left Hand", notes: [[48, 0, 1], [50, 5, 1]] },
        { name: "Right Hand", notes: [[72, 0.5, 1]] },
      ]),
    );
    expect(s.handSource).toBe("named");
    expect(s.notes.map((n) => [n.pitch, n.hand])).toEqual([[48, "L"], [72, "R"], [50, "L"]]);
    expect(s.tempos[0].bpm).toBeCloseTo(120);
    // 4/4 at 120 bpm = 2 s bars for two bars, then 3/4 = 1.5 s bars until 6 s
    expect(s.bars.map((b) => +b.toFixed(3))).toEqual([0, 2, 4, 5.5]);
    expect(barAt(s.bars, 4.9)).toBe(2);
  });

  it("two unnamed tracks: first is the right hand; drums are skipped", () => {
    const s = songFromBytes(
      fixture([
        { name: "Piano 1", notes: [[40, 0, 1]] },
        { name: "Piano 2", notes: [[80, 0, 1]] },
        { name: "Drums", notes: [[36, 0, 1]] },
      ], true),
    );
    expect(s.handSource).toBe("tracks");
    expect(s.notes.map((n) => [n.pitch, n.hand])).toEqual([[40, "R"], [80, "L"]]);
  });

  it("one track: colours split by pitch at middle C", () => {
    const s = songFromBytes(fixture([{ name: "", notes: [[59, 0, 1], [60, 0, 1]] }]));
    expect(s.handSource).toBe("pitch");
    expect(s.notes.map((n) => n.hand)).toEqual(["L", "R"]);
  });
});

describe("scheduler", () => {
  const notes: Note[] = Array.from({ length: 200 }, (_, i) => ({
    pitch: 60 + (i % 12),
    start: i * 0.07,
    end: i * 0.07 + 0.3,
    velocity: 0.7,
    hand: "R",
  }));

  /** Plays to 14.5 s with seeks; returns what sounded and the song-time span of each pass. */
  function run(speed: number, seeks: { at: number; to: number }[]) {
    let src = 100; // fake audio clock
    const clock = new Clock(() => src);
    clock.speed = speed;
    const got = new Map<number, number[]>(); // note index -> scheduled source times
    const s = new Scheduler(notes, clock, (n, time) => {
      const i = notes.indexOf(n);
      got.set(i, [...(got.get(i) ?? []), time]);
    });
    clock.play();
    s.reset();
    const passes: { from: number; until: number }[] = [{ from: 0, until: 0 }];
    const plan = [...seeks];
    while (clock.now() < 14.5) {
      if (plan.length && clock.now() >= plan[0].at) {
        passes[passes.length - 1].until = clock.now();
        const to = plan.shift()!.to;
        clock.seek(to);
        passes.push({ from: to, until: 0 });
        // the app calls piano.stopAll() here: notes queued for later never sound
        for (const [i, times] of got) got.set(i, times.filter((t) => t <= src));
        s.reset();
      }
      s.tick();
      src += 0.025 + Math.random() * 0.01; // jittery timer
    }
    passes[passes.length - 1].until = clock.now() + s.lookahead * speed; // still queued at the end
    const expected = (t: number) => passes.filter((p) => p.from <= t && t < p.until).length;
    return { got, expected };
  }

  it("schedules every note once at its time (±1 ms)", () => {
    let src = 50;
    const clock = new Clock(() => src);
    const got: { i: number; time: number }[] = [];
    const s = new Scheduler(notes, clock, (n, time) => got.push({ i: notes.indexOf(n), time }));
    clock.play();
    s.reset();
    while (clock.now() < 15) {
      s.tick();
      src += 0.025;
    }
    expect(got.map((g) => g.i)).toEqual(notes.map((_, i) => i));
    for (const g of got) expect(Math.abs(g.time - (50 + notes[g.i].start))).toBeLessThan(0.001);
  });

  it("after seeks: each note sounds once per pass over it, at its exact time (also at 0.5x)", () => {
    for (const [speed, seeks] of [
      [0.5, []],
      [1, [{ at: 3, to: 8 }, { at: 10, to: 2 }]],
      [0.75, [{ at: 1, to: 1 }, { at: 5.02, to: 5.02 }]],
    ] as const) {
      const { got, expected } = run(speed, [...seeks]);
      notes.forEach((n, i) => {
        expect(got.get(i)?.length ?? 0, `note at ${n.start} speed ${speed}`).toBe(expected(n.start));
      });
    }
    const { got } = run(0.5, []);
    for (const [i, times] of got) expect(Math.abs(times[0] - (100 + notes[i].start / 0.5))).toBeLessThan(0.001);
  });

  it("skips filtered notes", () => {
    let src = 0;
    const clock = new Clock(() => src);
    const played: Note[] = [];
    const s = new Scheduler(notes, clock, (n) => played.push(n), (n) => n.pitch !== 60);
    clock.play();
    s.reset();
    while (clock.now() < 15) {
      s.tick();
      src += 0.025;
    }
    expect(played.some((n) => n.pitch === 60)).toBe(false);
    expect(played.length).toBe(notes.filter((n) => n.pitch !== 60).length);
  });
});

describe("clock", () => {
  it("pause holds time, seek moves it, speed scales it", () => {
    let src = 10;
    const c = new Clock(() => src);
    c.play();
    src = 12;
    expect(c.now()).toBe(2);
    c.pause();
    src = 20;
    expect(c.now()).toBe(2);
    c.seek(30);
    c.play();
    c.speed = 0.5;
    src = 24;
    expect(c.now()).toBe(32);
    expect(c.toSource(33)).toBe(26);
  });
});

describe("transport and key lights", () => {
  it("parses mm:ss", () => {
    expect(parseTime("1:23")).toBe(83);
    expect(parseTime("83")).toBe(83);
    expect(parseTime("0:05.5")).toBe(5.5);
    expect(parseTime("1:75")).toBeNull();
    expect(parseTime("abc")).toBeNull();
  });

  it("lights keys only while their note sounds", () => {
    const ns: Note[] = [
      { pitch: 60, start: 1, end: 2, velocity: 1, hand: "R" },
      { pitch: 48, start: 1.5, end: 3, velocity: 1, hand: "L" },
    ];
    expect([...litKeys(ns, 0.99, () => true)]).toEqual([]);
    expect([...litKeys(ns, 1, () => true)]).toEqual([[60, "R"]]);
    expect([...litKeys(ns, 1.6, () => true)]).toEqual([[60, "R"], [48, "L"]]);
    expect([...litKeys(ns, 2.5, () => true)]).toEqual([[48, "L"]]);
  });

  it("shows back-to-back repeats of one key as separate presses", () => {
    const ns: Note[] = [
      { pitch: 63, start: 1, end: 1.5, velocity: 1, hand: "R" },
      { pitch: 63, start: 1.5, end: 2, velocity: 1, hand: "R" }, // starts the moment the first ends
    ];
    expect(shownEnd(ns[0])).toBeCloseTo(1.5 - RELEASE, 9);
    expect(litKeys(ns, 1.4, () => true).has(63)).toBe(true);
    expect(litKeys(ns, 1.5 - RELEASE / 2, () => true).has(63)).toBe(false); // key up between presses
    expect(litKeys(ns, 1.5, () => true).has(63)).toBe(true);
    const tiny: Note = { pitch: 60, start: 0, end: 0.08, velocity: 1, hand: "L" };
    expect(shownEnd(tiny)).toBeCloseTo(0.06, 9); // short notes lose at most a quarter
  });
});
