// App wiring: open/drop a MIDI file -> Song; clock + look-ahead scheduler drive the piano;
// a requestAnimationFrame loop draws falling bars and lit keys from the same clock.
// Learning controls (Phase 8): speed, A–B loop, per-hand and quiet-note filters, original audio.
// Songs panel (Phase 9): upload to the local backend, then the result opens here.
// Wait mode (Phase 10): the clock holds at each chord of the practised hands until it is played
// on the computer keyboard or a MIDI keyboard; those notes are not auto-played.
import { OriginalAudio } from "./audio/original";
import { Piano } from "./audio/synth";
import { api, type SongEntry } from "./api";
import { Clock, type Loop } from "./clock";
import { mountHandControls, NoteFilter } from "./controls/hands";
import { LibraryPanel } from "./controls/library";
import { LoopControls } from "./controls/loop";
import { clampSpeed, Transport } from "./controls/transport";
import { drawKeyboard } from "./render/keyboard";
import { type Key, keyLayout } from "./render/layout";
import { drawNotes, litKeys } from "./render/notes";
import { Scheduler } from "./scheduler";
import { barAt, type Song, songFromBytes } from "./song";
import { mountWaitControls } from "./wait/controls";
import { KeyboardPiano, MidiInput, noteName, OCTAVE_DOWN, OCTAVE_UP } from "./wait/inputs";
import { stepClock, WaitMode } from "./wait/waitMode";

export function appTitle(): string {
  return "Song MIDI Player";
}

const PX_PER_SEC = 180;
const KEYBOARD_FRACTION = 0.16;

function start(root: HTMLElement): void {
  root.innerHTML = `<div class="bar transport"></div><div class="strip-host"></div>
    <div class="bar learn"><button class="btn songs" hidden>Songs</button><span class="hands"></span><span class="loop"></span><span class="wait"></span></div>
    <canvas></canvas><div class="drop">Drop a MIDI file here</div><pre class="debug" hidden></pre>`;
  const canvas = root.querySelector("canvas")!;
  const ctx = canvas.getContext("2d")!;
  const drop = root.querySelector<HTMLDivElement>(".drop")!;
  const debug = root.querySelector<HTMLPreElement>(".debug")!;

  const piano = new Piano();
  const clock = new Clock(() => piano.now());
  const original = new OriginalAudio(clock);
  const filter = new NoteFilter();
  let song: Song | null = null;
  let samplesReady = false;
  const wait = new WaitMode(filter.shown);
  const kb = new KeyboardPiano();
  let held = false; // clock stopped by wait mode (still "playing" for the user)
  const marks = new Map<number, { colour: string; until: number }>();
  const scheduler = new Scheduler(
    [],
    clock,
    (n, time, dur) => piano.play(n.pitch, time, dur, n.velocity),
    (n) => filter.audible(n) && !wait.required(n), // the player plays the waited-for notes
  );
  scheduler.capNow = () => wait.horizon();
  scheduler.capFrom = (t) => wait.firstFrom(t);

  /** Any change of time, speed, loop or filters: drop queued notes and reschedule from now. */
  const restart = () => {
    piano.stopAll();
    if (song) wait.rebuild(song.notes, clock.now());
    scheduler.reset();
    original.sync(true);
  };

  /** Each frame and after each key press: hold at the pending chord or go on once it is played. */
  const waitStep = () => {
    if (!song) return;
    const was = held;
    held = stepClock(wait, clock, held);
    if (held === was) return;
    original.sync(true);
    transport.setStatus(held ? `Waiting for ${wait.next()!.pitches.map(noteName).join(" + ")}` : "");
  };

  const seek = (t: number) => {
    if (!song) return;
    clock.seek(Math.min(Math.max(0, t), song.duration));
    restart();
  };

  const setSpeed = (s: number) => {
    clock.speed = clampSpeed(s);
    transport.showSpeed(clock.speed);
    restart();
  };

  const transport = new Transport(root.querySelector(".transport")!, {
    open: (f) => f.arrayBuffer().then(load),
    toggle: async () => {
      if (!song || !samplesReady) return;
      if (clock.playing || held) {
        held = false;
        clock.pause();
        piano.stopAll();
        original.sync(true);
        return;
      }
      await piano.start(); // first click unlocks audio (browser rule)
      if (clock.now() >= song.duration) clock.seek(loops.active?.start ?? 0);
      clock.play();
      restart();
    },
    seek,
    seekBar: (bar) => song && seek(song.bars[Math.min(bar, song.bars.length) - 1]),
    seekBy: (dt) => seek(clock.now() + dt),
    speed: setSpeed,
    openAudio: (f) => {
      original.load(URL.createObjectURL(f));
      transport.enableMix();
      transport.setStatus(`Original audio: ${f.name}`);
    },
    mix: (m) => {
      piano.volume = Math.min(1, 2 * (1 - m));
      original.volume = Math.min(1, 2 * m);
    },
    loopToggle: () => loops.toggleLoop(),
    reserved: (code) => wait.enabled && kb.isPianoKey(code),
  });

  const loops = new LoopControls(root.querySelector(".strip-host")!, root.querySelector(".loop")!, {
    set: (l: Loop | null) => {
      clock.loop = l;
      if (l && (clock.now() < l.start || clock.now() >= l.end)) clock.seek(l.start);
      restart();
    },
    now: () => clock.now(),
    duration: () => song?.duration ?? 0,
    bars: () => song?.bars ?? [],
  });

  mountHandControls(root.querySelector(".hands")!, filter, restart);

  const midi = new MidiInput(
    (p, v) => keyDown(p, v),
    (p) => keyUp(p),
  );
  const waitUi = mountWaitControls(root.querySelector(".wait")!, wait, kb, midi, restart);
  const keyDown = (pitch: number, velocity = 0.8) => {
    void piano.start();
    piano.down(pitch, velocity);
    const r = wait.press(pitch, clock.now());
    marks.set(pitch, r === "wrong" ? { colour: "#e5484d", until: performance.now() + 350 } : { colour: "#3fb950", until: Infinity });
    waitStep();
  };
  const keyUp = (pitch: number) => {
    piano.up(pitch);
    if (marks.get(pitch)?.until === Infinity) marks.delete(pitch);
  };
  const typing = (e: KeyboardEvent) => {
    const t = e.target as HTMLElement;
    return (t.tagName === "INPUT" && (t as HTMLInputElement).type !== "range" && (t as HTMLInputElement).type !== "checkbox") || t.tagName === "SELECT";
  };
  window.addEventListener("keydown", (e) => {
    if (!wait.enabled || typing(e) || !kb.isPianoKey(e.code)) return;
    e.preventDefault();
    if (e.repeat) return;
    if (e.code === OCTAVE_UP || e.code === OCTAVE_DOWN) {
      kb.shift(e.code === OCTAVE_UP ? 1 : -1);
      waitUi.showRange();
      return;
    }
    keyDown(kb.pitchOf(e.code)!);
  });
  window.addEventListener("keyup", (e) => {
    const p = wait.enabled ? kb.pitchOf(e.code) : null;
    if (p !== null) keyUp(p);
  });

  const openFromServer = async (s: SongEntry) => {
    try {
      load(await api.midi(s.id));
    } catch (e) {
      transport.setStatus(`Could not open ${s.name}: ${(e as Error).message}`);
      return;
    }
    if (s.has_audio) {
      original.load(api.audioUrl(s.id));
      transport.enableMix();
    } else original.unload();
    transport.setStatus(`${s.name}: ${song?.notes.length ?? 0} notes${s.has_audio ? ", original audio loaded" : ""}`);
  };
  const songsBtn = root.querySelector<HTMLButtonElement>(".songs")!;
  const library = new LibraryPanel(songsBtn, root, { open: openFromServer, status: (t) => transport.setStatus(t) });
  void library.init().then((ok) => {
    songsBtn.hidden = !ok; // no backend (plain `npm run dev`): MIDI files still work
    if (ok) drop.textContent = "Drop a MIDI file here, or press Songs to upload a song";
  });

  const load = (bytes: ArrayBuffer) => {
    try {
      song = songFromBytes(bytes);
    } catch (e) {
      transport.setStatus(`Not a readable MIDI file (${(e as Error).message})`);
      return;
    }
    clock.pause();
    loops.apply(null);
    clock.seek(0);
    scheduler.setNotes(song.notes);
    restart();
    drop.hidden = true;
    transport.setReady(samplesReady, song.duration);
    transport.setStatus(`${song.notes.length} notes, ${song.bars.length} bars, hands: ${song.handSource}`);
  };

  transport.setStatus("Loading piano samples...");
  piano
    .load()
    .then(() => {
      samplesReady = true;
      transport.setStatus(song ? "" : "Piano ready. Open or drop a MIDI file.");
      if (song) transport.setReady(true, song.duration);
    })
    .catch(() => transport.setStatus("Piano samples missing: run uv run python scripts/fetch_samples.py"));

  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files[0];
    if (!f) return;
    if (f.type.startsWith("audio/") && !/midi/.test(f.type)) {
      original.load(URL.createObjectURL(f));
      transport.enableMix();
    } else f.arrayBuffer().then(load);
  });
  window.addEventListener("keydown", (e) => {
    if (e.code === "KeyD" && !(wait.enabled && kb.isPianoKey("KeyD")) && (e.target as HTMLElement).tagName !== "INPUT")
      debug.hidden = !debug.hidden;
  });

  setInterval(() => scheduler.tick(), 25);
  setInterval(() => {
    if (clock.playing) original.sync();
  }, 250);

  let keys: Key[] = [];
  const resize = () => {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = canvas.getBoundingClientRect();
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    keys = keyLayout(width);
  };
  new ResizeObserver(resize).observe(canvas);

  let lastLoopCount = 0;
  const frame = () => {
    const { width, height } = canvas.getBoundingClientRect();
    const kbH = height * KEYBOARD_FRACTION;
    const kbTop = height - kbH;
    ctx.fillStyle = "#15161a";
    ctx.fillRect(0, 0, width, height);
    if (song && keys.length) {
      if (clock.playing && !clock.loop && clock.now() >= song.duration) {
        clock.pause();
        original.sync(true);
      }
      clock.now(); // may wrap the loop
      if (clock.loopCount !== lastLoopCount) {
        lastLoopCount = clock.loopCount;
        wait.reset(clock.loop?.start ?? clock.now()); // practise the loop's chords again
        original.sync(true); // the audio element jumps back with the loop
      }
      waitStep(); // may stop the clock at the pending chord
      const now = clock.now();
      drawNotes(ctx, song.notes, keys, song.bars, now, kbTop, PX_PER_SEC, filter.shown);
      const t = performance.now();
      const mk = new Map<number, string>();
      for (const [p, m] of marks) if (m.until > t) mk.set(p, m.colour);
      const lit = litKeys(song.notes, now, filter.shown);
      const c = held ? wait.next() : null; // light every key of the chord being waited for
      c?.pitches.forEach((p, i) => lit.set(p, c.hands[i]));
      drawKeyboard(ctx, keys, kbTop, kbH, lit, mk);
      transport.update(now, song.duration, barAt(song.bars, now) + 1, clock.playing || held);
      if (!debug.hidden) {
        debug.textContent = `drift ${(original.lastDrift * 1000).toFixed(0)} ms, resyncs ${original.resyncs}, speed ${clock.speed}, loops ${clock.loopCount}`;
      }
    } else if (keys.length) {
      drawKeyboard(ctx, keys, kbTop, kbH, new Map());
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

if (typeof document !== "undefined") {
  const root = document.querySelector<HTMLDivElement>("#app");
  if (root) start(root);
}
