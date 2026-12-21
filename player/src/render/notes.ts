// Falling bars and bar lines. Only notes inside the visible time window are drawn.
// A repeated key is shown as separate presses: each bar and key light stops RELEASE early,
// white-key bars are drawn under black-key bars, and every bar gets a dark outline.
import type { Note } from "../song";
import { HAND_COLOUR } from "./keyboard";
import { isBlack, type Key, LOW, timeToY } from "./layout";

const MAX_NOTE = 30; // s; notes longer than this may start before the culling window
export const RELEASE = 0.05; // s of song time shown as "key up" at the end of each note

/** Where a note stops being drawn/lit: a little before its real end, so back-to-back repeats
 * of one key show a gap. Sound is unchanged. */
export function shownEnd(n: Note): number {
  return n.end - Math.min(RELEASE, 0.25 * (n.end - n.start));
}

const DARK: Record<string, string> = { R: "#2f6fc4", L: "#c9601f" }; // black-key shade

/** First index whose start >= t (notes sorted by start). */
export function firstAtOrAfter(notes: Note[], t: number): number {
  let lo = 0;
  let hi = notes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (notes[mid].start < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function drawNotes(
  ctx: CanvasRenderingContext2D,
  notes: Note[],
  keys: Key[],
  bars: number[],
  now: number,
  keyboardTop: number,
  pxPerSec: number,
  visible: (n: Note) => boolean,
): void {
  const ahead = keyboardTop / pxPerSec; // seconds visible above the keyboard
  const width = keys[keys.length - 1].x + keys[keys.length - 1].w;

  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.fillStyle = "rgba(255,255,255,0.35)";
  ctx.font = "11px system-ui";
  bars.forEach((b, i) => {
    if (b < now || b > now + ahead) return;
    const y = Math.round(timeToY(b, now, keyboardTop, pxPerSec)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
    ctx.fillText(String(i + 1), 4, y - 3);
  });

  const from = firstAtOrAfter(notes, now - MAX_NOTE);
  const black: Note[] = [];
  const draw = (n: Note, k: Key, colour: string, inset: number) => {
    const bottom = Math.min(timeToY(n.start, now, keyboardTop, pxPerSec), keyboardTop);
    const top = timeToY(shownEnd(n), now, keyboardTop, pxPerSec);
    const h = Math.max(2, bottom - top);
    ctx.globalAlpha = 0.55 + 0.45 * n.velocity;
    ctx.fillStyle = colour;
    ctx.fillRect(k.x + inset, top, k.w - 2 * inset, h);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = "rgba(0,0,0,0.75)";
    ctx.strokeRect(k.x + inset + 0.5, top + 0.5, k.w - 2 * inset - 1, h - 1);
  };
  for (let i = from; i < notes.length; i++) {
    const n = notes[i];
    if (n.start > now + ahead) break;
    if (shownEnd(n) < now || !visible(n)) continue;
    const k = keys[n.pitch - LOW];
    if (!k) continue;
    if (isBlack(n.pitch)) black.push(n);
    else draw(n, k, HAND_COLOUR[n.hand], 1);
  }
  for (const n of black) draw(n, keys[n.pitch - LOW], DARK[n.hand], 0); // on top of white-key bars
}

/** Pitches sounding at `now`, with their hand. */
export function litKeys(notes: Note[], now: number, visible: (n: Note) => boolean): Map<number, Note["hand"]> {
  const lit = new Map<number, Note["hand"]>();
  const to = firstAtOrAfter(notes, now + 1e-6);
  for (let i = firstAtOrAfter(notes, now - MAX_NOTE); i < to; i++) {
    const n = notes[i];
    if (shownEnd(n) > now && visible(n)) lit.set(n.pitch, n.hand);
  }
  return lit;
}
