// MIDI file -> Song: notes with hands, tempo map and bar start times (plan 6.3 MIDI contract).
import { Midi } from "@tonejs/midi";

export type Hand = "L" | "R";

export interface Note {
  pitch: number; // MIDI 21-108
  start: number; // seconds
  end: number;
  velocity: number; // 0-1
  hand: Hand;
}

export interface Song {
  notes: Note[]; // sorted by start, then pitch
  duration: number;
  bars: number[]; // bar start times in seconds
  tempos: { time: number; bpm: number }[];
  handSource: "named" | "tracks" | "pitch";
}

const SPLIT_PITCH = 60; // middle C: one-track files get colours by pitch only

export function songFromBytes(bytes: ArrayBuffer | Uint8Array): Song {
  return songFromMidi(new Midi(bytes));
}

export function songFromMidi(midi: Midi): Song {
  const tracks = midi.tracks.filter((t) => t.notes.length > 0 && t.channel !== 9); // skip drums
  const named = tracks.map((t) => (/right/i.test(t.name) ? "R" : /left/i.test(t.name) ? "L" : null));
  let handSource: Song["handSource"] = "pitch";
  if (named.some((h) => h !== null)) handSource = "named";
  else if (tracks.length >= 2) handSource = "tracks";

  const notes: Note[] = [];
  tracks.forEach((t, i) => {
    for (const n of t.notes) {
      let hand: Hand;
      if (handSource === "named") hand = named[i] ?? "L";
      else if (handSource === "tracks") hand = i === 0 ? "R" : "L";
      else hand = n.midi >= SPLIT_PITCH ? "R" : "L";
      notes.push({ pitch: n.midi, start: n.time, end: n.time + n.duration, velocity: n.velocity, hand });
    }
  });
  notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const duration = notes.reduce((m, n) => Math.max(m, n.end), 0);

  return {
    notes,
    duration,
    bars: barTimes(midi, duration),
    tempos: midi.header.tempos.map((t) => ({ time: midi.header.ticksToSeconds(t.ticks), bpm: t.bpm })),
    handSource,
  };
}

/** Bar starts from the time-signature events (4/4 if none), converted through the tempo map. */
export function barTimes(midi: Midi, duration: number): number[] {
  const h = midi.header;
  const sigs = [...h.timeSignatures].sort((a, b) => a.ticks - b.ticks);
  if (sigs.length === 0 || sigs[0].ticks > 0) sigs.unshift({ ticks: 0, timeSignature: [4, 4] });
  const endTicks = h.secondsToTicks(duration);
  const bars: number[] = [];
  for (let i = 0; i < sigs.length; i++) {
    const [num, den] = sigs[i].timeSignature;
    const barTicks = (h.ppq * 4 * num) / den;
    const until = i + 1 < sigs.length ? sigs[i + 1].ticks : endTicks;
    if (barTicks <= 0) continue;
    for (let t = sigs[i].ticks; t < until; t += barTicks) bars.push(h.ticksToSeconds(t));
  }
  return bars.length ? bars : [0];
}

/** Index of the bar containing time t (0-based). */
export function barAt(bars: number[], t: number): number {
  let lo = 0;
  let hi = bars.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (bars[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
