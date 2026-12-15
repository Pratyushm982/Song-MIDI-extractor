// Placeholder entry point. The falling-notes player is built in Phase 7.

export function appTitle(): string {
  return "Song MIDI Player";
}

if (typeof document !== "undefined") {
  const root = document.querySelector<HTMLDivElement>("#app");
  if (root) {
    root.textContent = `${appTitle()}: coming soon`;
  }
}
