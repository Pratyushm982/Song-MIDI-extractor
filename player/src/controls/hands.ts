// Which notes sound and which are drawn: per-hand sound/visibility toggles plus the
// quiet-note threshold (ghost notes from separator bleed are mostly quiet; D29).
import type { Hand, Note } from "../song";

export class NoteFilter {
  sound: Record<Hand, boolean> = { R: true, L: true };
  visible: Record<Hand, boolean> = { R: true, L: true };
  minVelocity = 0; // MIDI 0-127; notes below it are hidden and muted

  private loud(n: Note): boolean {
    return n.velocity * 127 >= this.minVelocity - 1e-9;
  }

  audible = (n: Note): boolean => this.sound[n.hand] && this.loud(n);
  shown = (n: Note): boolean => this.visible[n.hand] && this.loud(n);
}

/** Mounts the hand and quiet-note controls; `changed` runs after any toggle. */
export function mountHandControls(root: HTMLElement, f: NoteFilter, changed: () => void): void {
  root.innerHTML = `
    <span class="group">Right <label><input type="checkbox" data-h="R" data-k="sound" checked>sound</label>
      <label><input type="checkbox" data-h="R" data-k="visible" checked>bars</label></span>
    <span class="group">Left <label><input type="checkbox" data-h="L" data-k="sound" checked>sound</label>
      <label><input type="checkbox" data-h="L" data-k="visible" checked>bars</label></span>
    <label class="group" title="Hide and mute notes quieter than this (ghost notes)">Quiet notes
      <input class="quiet" type="range" min="0" max="80" step="1" value="0"><span class="quiet-v">off</span></label>`;
  root.querySelectorAll<HTMLInputElement>("input[data-h]").forEach((box) =>
    box.addEventListener("change", () => {
      f[box.dataset.k as "sound" | "visible"][box.dataset.h as Hand] = box.checked;
      changed();
    }),
  );
  const quiet = root.querySelector<HTMLInputElement>("input.quiet")!;
  const label = root.querySelector<HTMLSpanElement>(".quiet-v")!;
  quiet.addEventListener("input", () => {
    f.minVelocity = Number(quiet.value);
    label.textContent = f.minVelocity ? `< ${f.minVelocity}` : "off";
    changed();
  });
}
