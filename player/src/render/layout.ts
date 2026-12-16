// 88-key geometry and the time -> y mapping shared by the keyboard and the falling bars.

export const LOW = 21; // A0
export const HIGH = 108; // C8
const BLACK = new Set([1, 3, 6, 8, 10]); // pitch classes of black keys
const BLACK_WIDTH = 0.6; // of a white key

export interface Key {
  pitch: number;
  x: number;
  w: number;
  black: boolean;
}

export const isBlack = (pitch: number): boolean => BLACK.has(pitch % 12);

/** Key rectangles across `width` px: 52 equal white keys, black keys centred on the gap. */
export function keyLayout(width: number): Key[] {
  const whiteW = width / 52;
  const keys: Key[] = [];
  let white = 0;
  for (let p = LOW; p <= HIGH; p++) {
    if (isBlack(p)) {
      const w = whiteW * BLACK_WIDTH;
      keys.push({ pitch: p, x: white * whiteW - w / 2, w, black: true });
    } else {
      keys.push({ pitch: p, x: white * whiteW, w: whiteW, black: false });
      white++;
    }
  }
  return keys;
}

/**
 * y of a note's bottom edge: on `keyboardTop` exactly when song time `now` equals the
 * note's start, and `pxPerSec` higher for every second still to go.
 */
export function timeToY(start: number, now: number, keyboardTop: number, pxPerSec: number): number {
  return keyboardTop - (start - now) * pxPerSec;
}
