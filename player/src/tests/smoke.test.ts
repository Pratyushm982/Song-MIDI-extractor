import { describe, expect, it } from "vitest";
import { appTitle } from "../main";

describe("player skeleton", () => {
  it("has a title", () => {
    expect(appTitle()).toBe("Song MIDI Player");
  });
});
