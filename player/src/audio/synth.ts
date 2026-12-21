// Piano sound: Tone.js Sampler over self-hosted Salamander Grand Piano samples
// (CC BY 3.0, Alexander Holm), fetched into public/samples/ by scripts/fetch_samples.py.
import * as Tone from "tone";

const NAMES = ["C", "Ds", "Fs", "A"]; // every minor third; the sampler repitches between them

export function sampleUrls(): Record<string, string> {
  const urls: Record<string, string> = { A0: "A0.mp3" };
  for (let oct = 1; oct <= 7; oct++) {
    for (const n of NAMES) urls[`${n.replace("s", "#")}${oct}`] = `${n}${oct}.mp3`;
  }
  urls.C8 = "C8.mp3";
  return urls;
}

export class Piano {
  private sampler: Tone.Sampler | null = null;
  volume = 1;

  /** Loads samples; resolves when every sample is ready. */
  load(baseUrl = `${import.meta.env.BASE_URL}samples/`): Promise<void> {
    return new Promise((resolve, reject) => {
      this.sampler = new Tone.Sampler({
        urls: sampleUrls(),
        baseUrl,
        release: 1,
        onload: () => resolve(),
        onerror: (e) => reject(e),
      }).toDestination();
    });
  }

  /** Browsers only allow audio after a user gesture: call from the first play click. */
  async start(): Promise<void> {
    await Tone.start();
  }

  /** Raw audio-clock time (Tone.now() adds Tone's own look-ahead; we schedule ourselves). */
  now(): number {
    return Tone.getContext().currentTime;
  }

  play(pitch: number, time: number, duration: number, velocity: number): void {
    this.sampler?.triggerAttackRelease(Tone.Frequency(pitch, "midi").toNote(), duration, time, velocity * this.volume);
  }

  /** A key pressed by the player (wait mode): sounds until up(). */
  down(pitch: number, velocity = 0.8): void {
    this.sampler?.triggerAttack(Tone.Frequency(pitch, "midi").toNote(), undefined, velocity * this.volume);
  }

  up(pitch: number): void {
    this.sampler?.triggerRelease(Tone.Frequency(pitch, "midi").toNote());
  }

  /** Silence everything, including notes scheduled ahead (pause / seek). */
  stopAll(): void {
    this.sampler?.releaseAll();
  }
}
