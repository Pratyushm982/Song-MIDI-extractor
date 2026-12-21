// Draws the 88-key keyboard; keys sounding at the current time light up in their hand colour.
import type { Hand } from "../song";
import type { Key } from "./layout";

export const HAND_COLOUR: Record<Hand, string> = { R: "#4f9dff", L: "#ff8a3d" };

export function drawKeyboard(
  ctx: CanvasRenderingContext2D,
  keys: Key[],
  top: number,
  height: number,
  lit: Map<number, Hand>,
  marks: Map<number, string> = new Map(), // wait mode: pressed (green) / wrong (red) keys
): void {
  const blackH = height * 0.62;
  for (const k of keys) {
    if (k.black) continue;
    const hand = lit.get(k.pitch);
    ctx.fillStyle = marks.get(k.pitch) ?? (hand ? HAND_COLOUR[hand] : "#f4f4f0");
    ctx.fillRect(k.x, top, k.w, height);
    ctx.strokeStyle = "#333";
    ctx.strokeRect(k.x + 0.5, top + 0.5, k.w - 1, height - 1);
  }
  for (const k of keys) {
    if (!k.black) continue;
    const hand = lit.get(k.pitch);
    ctx.fillStyle = marks.get(k.pitch) ?? (hand ? HAND_COLOUR[hand] : "#1b1b1b");
    ctx.fillRect(k.x, top, k.w, blackH);
  }
  ctx.fillStyle = "#c0392b"; // the line notes land on
  ctx.fillRect(0, top - 2, keys.length ? keys[keys.length - 1].x + keys[keys.length - 1].w : 0, 2);
}
