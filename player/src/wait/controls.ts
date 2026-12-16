// Wait-mode controls in the learn bar: on/off, which hands to play, accept partial chords,
// computer-keyboard octave and the MIDI device picker.
import type { Hand } from "../song";
import type { KeyboardPiano, MidiInput } from "./inputs";
import type { WaitMode } from "./waitMode";

export function mountWaitControls(
  root: HTMLElement,
  wait: WaitMode,
  kb: KeyboardPiano,
  midi: MidiInput,
  changed: () => void,
): { showRange(): void } {
  root.innerHTML = `
    <label title="Stop at each chord until you press it"><input type="checkbox" class="w-on">Wait mode</label>
    <span class="w-opts" hidden>
      play <label><input type="checkbox" data-h="R" checked>R</label><label><input type="checkbox" data-h="L" checked>L</label>
      <label title="Go on when any key of the chord is pressed"><input type="checkbox" class="w-partial">accept partial</label>
      <span class="w-range" title="Computer keys Z–/ and Q–P; ↑/↓ shift the octave"></span>
      <select class="w-midi" aria-label="MIDI keyboard"></select>
    </span>`;
  const q = <T extends Element>(s: string) => root.querySelector(s) as T;
  const opts = q<HTMLSpanElement>(".w-opts");
  const range = q<HTMLSpanElement>(".w-range");
  const select = q<HTMLSelectElement>(".w-midi");
  const showRange = () => (range.textContent = `keys ${kb.range()}`);
  showRange();

  q<HTMLInputElement>(".w-on").addEventListener("change", async (e) => {
    wait.enabled = (e.target as HTMLInputElement).checked;
    opts.hidden = !wait.enabled;
    changed();
    if (wait.enabled && !select.options.length) {
      const devices = await midi.open();
      if (devices === null) select.innerHTML = "<option>MIDI: not available</option>";
      else if (!devices.length) select.innerHTML = "<option>MIDI: no device</option>";
      else {
        select.innerHTML = devices.map((d) => `<option value="${d.id}"></option>`).join("");
        devices.forEach((d, i) => (select.options[i].textContent = `MIDI: ${d.name}`));
        midi.select(devices[0].id);
      }
      select.disabled = !devices?.length;
    }
  });
  select.addEventListener("change", () => midi.select(select.value));
  root.querySelectorAll<HTMLInputElement>("input[data-h]").forEach((box) =>
    box.addEventListener("change", () => {
      wait.hands[box.dataset.h as Hand] = box.checked;
      changed();
    }),
  );
  q<HTMLInputElement>(".w-partial").addEventListener("change", (e) => {
    wait.acceptPartial = (e.target as HTMLInputElement).checked;
  });
  return { showRange };
}
