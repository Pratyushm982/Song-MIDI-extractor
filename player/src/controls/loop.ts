// A–B loop: by bars ("17-24"), by dragging on the strip under the seek bar, or A/B at the
// current time. L toggles the last loop on and off.
import type { Loop } from "../clock";

/** "17-24" / "17–24" / "17" -> loop from the start of the first bar to the end of the last. */
export function barsToLoop(text: string, bars: number[], duration: number): Loop | null {
  const m = text.trim().match(/^(\d+)\s*(?:[-–to]+\s*(\d+))?$/);
  if (!m) return null;
  const a = Number(m[1]);
  const b = m[2] ? Number(m[2]) : a;
  if (a < 1 || b < a || a > bars.length) return null;
  return { start: bars[a - 1], end: b < bars.length ? bars[b] : duration };
}

export interface LoopHandlers {
  set(loop: Loop | null): void;
  now(): number;
  duration(): number;
  bars(): number[];
}

export class LoopControls {
  private strip: HTMLDivElement;
  private region: HTMLDivElement;
  private label: HTMLSpanElement;
  private toggle: HTMLButtonElement;
  private last: Loop | null = null;
  active: Loop | null = null;
  private pendingA: number | null = null;

  constructor(stripHost: HTMLElement, root: HTMLElement, private readonly h: LoopHandlers) {
    stripHost.innerHTML = `<div class="loopstrip" title="Drag to set an A–B loop"><div class="loopregion" hidden></div></div>`;
    this.strip = stripHost.querySelector(".loopstrip")!;
    this.region = stripHost.querySelector(".loopregion")!;
    root.innerHTML = `
      <form class="loop-bars"><input placeholder="bars 17-24" size="9" aria-label="Loop bars"></form>
      <button class="btn a">A</button><button class="btn b">B</button>
      <button class="btn loop-toggle" disabled>Loop off</button><span class="loop-label"></span>`;
    this.label = root.querySelector(".loop-label")!;
    this.toggle = root.querySelector(".loop-toggle")!;

    root.querySelector<HTMLFormElement>("form.loop-bars")!.addEventListener("submit", (e) => {
      e.preventDefault();
      const input = (e.target as HTMLFormElement).querySelector("input")!;
      const l = barsToLoop(input.value, h.bars(), h.duration());
      if (l) this.apply(l);
      input.blur();
    });
    root.querySelector(".a")!.addEventListener("click", () => {
      this.pendingA = h.now();
      this.label.textContent = `A ${this.pendingA.toFixed(1)} s, now press B`;
    });
    root.querySelector(".b")!.addEventListener("click", () => {
      if (this.pendingA === null) return;
      const [s, t] = [this.pendingA, h.now()].sort((x, y) => x - y);
      this.pendingA = null;
      this.apply({ start: s, end: t });
    });
    this.toggle.addEventListener("click", () => this.toggleLoop());

    let dragFrom: number | null = null;
    const timeAt = (e: PointerEvent) => {
      const r = this.strip.getBoundingClientRect();
      return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * h.duration();
    };
    this.strip.addEventListener("pointerdown", (e) => {
      dragFrom = timeAt(e);
      this.strip.setPointerCapture(e.pointerId);
    });
    this.strip.addEventListener("pointermove", (e) => {
      if (dragFrom === null) return;
      const t = timeAt(e);
      this.draw({ start: Math.min(dragFrom, t), end: Math.max(dragFrom, t) });
    });
    this.strip.addEventListener("pointerup", (e) => {
      if (dragFrom === null) return;
      const t = timeAt(e);
      const l = { start: Math.min(dragFrom, t), end: Math.max(dragFrom, t) };
      dragFrom = null;
      if (l.end - l.start >= 0.5) this.apply(l);
      else this.draw(this.active);
    });
  }

  toggleLoop(): void {
    if (this.active) this.apply(null);
    else if (this.last) this.apply(this.last);
  }

  apply(l: Loop | null): void {
    this.active = l;
    if (l) this.last = l;
    this.h.set(l);
    this.toggle.disabled = !this.last;
    this.toggle.textContent = l ? "Loop on" : "Loop off";
    this.label.textContent = l ? `${l.start.toFixed(1)}–${l.end.toFixed(1)} s` : "";
    this.draw(l);
  }

  private draw(l: Loop | null): void {
    const d = this.h.duration();
    this.region.hidden = !l || d <= 0;
    if (!l || d <= 0) return;
    this.region.style.left = `${(l.start / d) * 100}%`;
    this.region.style.width = `${((l.end - l.start) / d) * 100}%`;
  }
}
